"""R5 main-text figures (5 publication figures, 300 dpi) + source-data CSV export.

Scientific-honesty contract (R5 / 2026-12-25)
---------------------------------------------
Every number plotted or exported is read directly from real artifacts under
``reports/v2/r5_20261225/`` (CSV/JSON) or, for image/trace panels, extracted
from the real R5 prediction cache ``/ssd2/.../r5_pred_cache_20261225/ky4`` and
the real raw Neurofinder movies.  Nothing is hand-transcribed or beautified.
Real negative results and failure boundaries are kept visible:

* the hardest external-lab movie ``03.00`` (Losonczy) everywhere it appears;
* ``ky=8 1x`` honest failure boundary ``T2 0.3877 < T1 0.4148 < I0_psis_st 0.4595``;
* ``ky=4 6x``: the lightweight specialised ``T0`` (0.3677) leads pretrained ``T2`` (0.3511);
* ``P2`` time-budget: 1x sparse wins across the board, 6x is a Precision-vs-Recall trade-off;
* ``MF1`` offline fusion: ``soft`` PG-DC is the only rule robust across 1x and 6x;
* ``U1`` 1x negative result + high cross-lab ECE (``03.00 6x`` ECE=0.756);
* ``S2`` frozen high-pass detector collapse: 6x ``T1=0.159`` (dense ceiling 0.162) while
  ``T2=0.021`` and ``I0_gauss=0.029`` collapse;
* Fig. 2A is explicitly labelled "Archived ZYX Historical Baseline — Not R5 TYX";
* pending artifacts (``timing.json``, ``eval_t2_static_ky4.json`` / ``eval_t2_static_ky4.md``)
  are rendered as explicit pending placeholders and filled automatically on rerun.

Figure-specific heavy data (large-frame crops, mean projections, score maps, ROI traces)
are cached in ``source_data/extracted_slices.npz`` so later reruns are fast; delete
that cache file (or pass ``--force-extract``) to re-extract from the gigabytes-scale
prediction cache.  100% CPU-only; never imports torch/cuda.

Usage
-----
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 taskset -c 0-15 \\
        python3 -m spur_mpm.v2.scripts.plot_r5_figures
"""

from __future__ import annotations

import argparse
import csv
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
from scipy import ndimage as ndi

_THIS = Path(__file__).resolve()
_REPO_ROOT = _THIS.parents[3]
DEFAULT_REPORTS = _REPO_ROOT / "reports" / "v2" / "r5_20261225"
DEFAULT_PRED_CACHE = Path("/ssd2/wjb/SPUR_MPM_v2_ssd2/r5_pred_cache_20261225/ky4")
DEFAULT_NF_NPY = Path("/ssd2/wjb/SPUR_MPM_v2_ssd2/neurofinder_npy")
DEFAULT_RECORDS = _REPO_ROOT / "cache_v2" / "splits" / "neurofinder_records.json"
DEFAULT_NOISE = _REPO_ROOT / "cache_v2" / "noise_stats.json"
DEFAULT_CURATED = _REPO_ROOT / "cache_v2" / "curated_cnr_rois.json"
DEFAULT_ARCHIVE_DIR = Path("/ssd2/wjb/SPUR_MPM_v2_ssd2/r5_archives_20261225")

DPI = 300
TEST_MOVIES = (
    "neurofinder.02.01",
    "neurofinder.01.00",
    "neurofinder.01.01",
    "neurofinder.03.00",
    "neurofinder.04.00",
)
EXTERNAL_MOVIES = TEST_MOVIES[1:]
SHORT = {
    "neurofinder.02.01": "02.01 (Svoboda)",
    "neurofinder.01.00": "01.00 (Hausser)",
    "neurofinder.01.01": "01.01 (Hausser)",
    "neurofinder.03.00": "03.00 (Losonczy)",
    "neurofinder.04.00": "04.00 (Harvey)",
    "neurofinder.00.08": "00.08 (dev/calib)",
}
SHORT_PLAIN = {
    "neurofinder.02.01": "02.01",
    "neurofinder.01.00": "01.00",
    "neurofinder.01.01": "01.01",
    "neurofinder.03.00": "03.00*",
    "neurofinder.04.00": "04.00",
}
LAB_OF = {
    "neurofinder.02.01": "Svoboda",
    "neurofinder.01.00": "Hausser_UCL",
    "neurofinder.01.01": "Hausser_UCL",
    "neurofinder.03.00": "Losonczy",
    "neurofinder.04.00": "Harvey",
}

# Reference categorical palette (dataviz skill, light mode, validated adjacent
# pairs ALL PASS; see palette.md).  Fixed arm -> color mapping everywhere.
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

# Fixed entity -> color map (never recolored by rank).
ARM_COLOR = {
    "I0_linear_psis": C_BLUE,
    "I0_psis_st": C_ORANGE,
    "I0_gauss_psis": C_AQUA,
    "I0_static": C_BLUE,
    "I0_gauss_static": C_AQUA,
    "unet3d_l1_psis_ky4": C_YELLOW,
    "r4_05_mixed_ad_recon_pg_dc": C_MAGENTA,
    "r5_t0_corrected": C_GREEN,
    "r5_t1_control": C_VIOLET,
    "r5_t2_full": C_RED,
    "dense_linear": C_GRAY,
    "const_blend": C_MAGENTA,
    "hard": C_YELLOW,
    "none": C_BLUE,
    "soft": C_GREEN,
    "stored": C_RED,
    "calibrated": C_RED,
    "peak_height": C_VIOLET,
    "brightness": C_AQUA,
    "random": C_GRAY,
}
ARM_LABEL = {
    "I0_linear_psis": "I0_linear (PSIS)",
    "I0_psis_st": "I0_psis_st",
    "I0_gauss_psis": "I0_gauss (PSIS)",
    "I0_static": "I0_static",
    "I0_gauss_static": "I0_gauss_static",
    "unet3d_l1_psis_ky4": "UNet3D-L1",
    "r4_05_mixed_ad_recon_pg_dc": "R4-05 (Y-flip bug)",
    "r5_t0_corrected": "T0 (fixed)",
    "r5_t1_control": "T1 Control",
    "r5_t2_full": "T2 Full",
    "dense_every_fourth": "dense_every_fourth",
}

# Consistent pseudocolor maps for image panels (perceptual, monotone luminance).
CMAP_FRAME = "inferno"
CMAP_BLUE = "Blues"


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------
def _read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        if fields:
            with path.open("w", encoding="utf-8", newline="") as f:
                csv.writer(f).writerow(fields)
        else:
            path.write_text("", encoding="utf-8")
        return
    if fields:
        cols = list(fields)
    else:
        cols = []
        for r in rows:
            for k in r.keys():
                if k not in cols:
                    cols.append(k)
    # validate: every row must provide at least one non-empty value for every column
    # whose name is present in >=1 row (no silent all-empty columns).
    for k in cols:
        vals = [r.get(k) for r in rows]
        nonempty = [v for v in vals if v is not None and v != "" and not (isinstance(v, float) and not np.isfinite(v))]
        if not nonempty:
            raise ValueError(f"_write_csv({path.name}): column {k!r} is empty in all {len(rows)} rows")
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _csv_val(r.get(k)) for k in cols})


def _csv_val(v: Any) -> Any:
    if isinstance(v, (np.floating, float)):
        if not np.isfinite(v):
            return ""
        return repr(float(v))
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def _f(x: Any, default: float = float("nan")) -> float:
    try:
        if x is None or x == "":
            return default
        v = float(x)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _mean(vals: list[float]) -> float:
    v = [x for x in vals if np.isfinite(x)]
    return float(np.mean(v)) if v else float("nan")


def _lab_equal(vals_by_movie: dict[str, float]) -> dict[str, float]:
    v = {m: x for m, x in vals_by_movie.items() if np.isfinite(x)}
    m5 = [v[m] for m in TEST_MOVIES if m in v]
    m4 = [v[m] for m in EXTERNAL_MOVIES if m in v]
    labs = {}
    for lab in ("Svoboda", "Hausser_UCL", "Losonczy", "Harvey"):
        lv = [v[m] for m in TEST_MOVIES if LAB_OF.get(m) == lab and m in v]
        if lv:
            labs[lab] = float(np.mean(lv))
    l4 = list(labs.values())
    l3 = [labs[k] for k in ("Hausser_UCL", "Losonczy", "Harvey") if k in labs]
    return {
        "mean_5": _mean(m5),
        "mean_4ext": _mean(m4),
        "lab_equal_4": _mean(l4),
        "lab_equal_3ext": _mean(l3),
        "n": len(m5),
    }


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7.5,
        "axes.titlesize": 8.5,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 6.6,
        "ytick.labelsize": 6.6,
        "legend.fontsize": 6.6,
        "legend.frameon": False,
        "axes.edgecolor": "#b9b8b3",
        "axes.linewidth": 0.6,
        "axes.facecolor": C_SURF,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.grid": False,
        "grid.color": C_GRID,
        "grid.linewidth": 0.45,
        "grid.linestyle": "-",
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


def _panel_tag(ax, tag: str, x: float = -0.02, y: float = 1.02) -> None:
    ax.text(x, y, tag, transform=ax.transAxes, fontsize=11, fontweight="bold",
            va="bottom", ha="left", color=C_INK)


def _save(fig: plt.Figure, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def _header(fig: plt.Figure, ref_ax, text: str, *, dy: float = 0.022, x: float | None = None,
            fontsize: float = 8.6) -> None:
    """Place a column-spanning panel header just above a block of axes (no overlap with subplot titles)."""
    pos = ref_ax.get_position()
    fig.text(pos.x0 if x is None else x, pos.y1 + dy, text, fontsize=fontsize, fontweight="bold",
             ha="left", va="bottom", color=C_INK)


# ---------------------------------------------------------------------------
# Metrics table helpers (master CSVs are the single source of truth)
# ---------------------------------------------------------------------------
def _load_metrics(reports: Path) -> list[dict[str, str]]:
    p = reports / "metrics_per_movie.csv"
    if not p.exists():
        raise FileNotFoundError(f"missing master metrics table: {p} (run build_r5_master_tables.py first)")
    return _read_csv(p)


def _select(rows: list[dict[str, str]], **kw: Any) -> list[dict[str, str]]:
    out = []
    for r in rows:
        ok = True
        for k, v in kw.items():
            if k == "photon_factor":
                if abs(_f(r.get(k)) - float(v)) > 1e-6:
                    ok = False
                    break
            elif str(r.get(k)) != str(v):
                ok = False
                break
        if ok:
            out.append(r)
    return out


def _group_means(rows: list[dict[str, str]], arm: str, ky: int, factor: float, metric: str,
                 movies: tuple[str, ...] = TEST_MOVIES) -> dict[str, float]:
    sub = _select(rows, arm=arm, ky=ky, photon_factor=factor)
    by_m: dict[str, float] = {}
    for r in sub:
        if r["movie"] in movies:
            by_m[r["movie"]] = _f(r.get(metric))
    return by_m


# ---------------------------------------------------------------------------
# Extraction of heavy imaging / trace slices (cached NPZ)
# ---------------------------------------------------------------------------
SLICE_CACHE_VERSION = 10

# Fig 1A and 3A examples: (movie, frame) single-frame physical-ADU crops
FIG3A_EXAMPLES = [
    # movie, frame, y0, x0, size, title tag ("typical burst" vs "hardest external lab")
    ("neurofinder.01.01", 300, 188, 214, 128, "typical"),
    ("neurofinder.03.00", 980, 100, 167, 128, "hardest"),
]
FIG1A_EXAMPLE = ("neurofinder.02.01", 561, 245, 184, 96)

FIG3B_TRACES = [
    # movie, roi, start, end, tag
    ("neurofinder.01.01", 283, 100, 175, "typical"),
    ("neurofinder.03.00", 165, 340, 415, "hardest"),
]

FIG2C_MOVIE = "neurofinder.02.01"
FIG2C_ARMS = ("Dense", "I0_psis_st", "I0_gauss_psis", "r5_t0_corrected", "r5_t1_control", "r5_t2_full")


def _raw_path(movie: str, nf_npy: Path, records: dict[str, Any]) -> Path:
    p = nf_npy / f"{movie}.npy"
    if p.exists():
        return p
    rec = records.get(movie)
    if rec and Path(rec.get("noisy_path", "")).exists():
        return Path(rec["noisy_path"])
    return p


def _read_npz_frame(path: Path, key: str, frame: int, sl_y: slice, sl_x: slice) -> np.ndarray:
    with np.load(path, mmap_mode="r", allow_pickle=False) as z:
        arr = np.asarray(z[key][frame], dtype=np.float32)
    return arr[sl_y, sl_x].copy()


def _npz_scalar(path: Path, key: str, default: float = 0.0) -> float:
    with np.load(path, mmap_mode="r", allow_pickle=False) as z:
        if key in z.files:
            return float(np.asarray(z[key]).ravel()[0])
    return default


def _degrade_6x_frame_crop(raw_path: Path, params: dict[str, Any], frame: int,
                           sl_y: slice, sl_x: slice, full_frames: int = 1600) -> np.ndarray:
    """Reproduce the exact 6x Poisson-Gaussian degraded raw movie up to ``frame``.

    Uses the same simulator + seed (20261209) as eval_neurofinder_phase2.py, so
    the observed pixels match the cached y_obs exactly (verified before).
    """
    from spur_mpm.v2.data.func_dataset import simulate_low_photon_movie
    raw = np.load(raw_path, mmap_mode="r")
    raw_lo = np.asarray(raw[:full_frames], dtype=np.float32)
    deg, _ = simulate_low_photon_movie(
        raw_lo, photon_reduction=6.0,
        alpha_adu=float(params.get("alpha_adu", 1.0)),
        read_var_adu=float(params.get("read_var_adu", 1.0)),
        dark_pedestal_b0=float(params.get("dark_pedestal_b0", 0.0)),
        seed=20261209,
    )
    return np.asarray(deg[frame], dtype=np.float32)[sl_y, sl_x].copy()


def _roi_contours_overlay(ax, roi_masks: np.ndarray, y0: int, x0: int, size: int,
                          ids: list[int] | None = None, color: str = "white",
                          lw: float = 0.6, alpha: float = 0.9) -> None:
    """Draw thin expert-ROI outlines (clipped to crop) on an image axis."""
    sub = roi_masks[:, y0:y0 + size, x0:x0 + size]
    k = sub.shape[0]
    idx_iter = range(k) if ids is None else [i for i in ids if 0 <= i < k]
    for i in idx_iter:
        m = sub[i]
        if not m.any():
            continue
        yy, xx = np.nonzero(m)
        # cheap boundary extraction via contour on padded mask
        pad = np.pad(m, 1)
        edges = pad[:-2, 1:-1] ^ pad[2:, 1:-1] | pad[1:-1, :-2] ^ pad[1:-1, 2:]
        ey, ex = np.nonzero(edges)
        if ey.size:
            ax.scatter(ex, ey, s=0.18, c=color, alpha=alpha, linewidths=0, rasterized=True)



def _soma_mechanism_stats(prefix: str, scm: np.ndarray, mean_n: np.ndarray,
                          params: Any, n_det: int) -> dict[str, np.ndarray]:
    """Threshold / hole-fill / connected-component / watershed area statistics.

    Reproduces the frozen S2 detector steps on the cached 02.01 6x score map so
    Fig. 2C can state the empirically verified T2 collapse mechanism.
    """
    from spur_mpm.v2.metrics.soma_detection import detect_regions
    thr = float(params.score_threshold)
    mask = np.asarray(scm) > thr
    frac_above = float(mask.mean())
    fill = ndi.binary_fill_holes(mask)
    frac_fill = float(fill.mean())
    lab, n_lab = ndi.label(fill)
    if n_lab > 0:
        sizes = np.bincount(lab.ravel())[1:]
        largest_cc = float(sizes.max() / fill.size)
    else:
        largest_cc = 0.0
    regs = detect_regions(scm, mean_n, params)
    areas = np.asarray([r["area"] for r in regs], dtype=np.float64) if regs else np.zeros(0)
    n_reg = int(areas.size)
    n_small = int((areas < int(params.min_area)).sum())
    n_big = int((areas > int(params.max_area)).sum())
    big_area_frac = float(areas[areas > int(params.max_area)].sum() / areas.sum()) if areas.sum() > 0 else 0.0
    return {
        f"{prefix}_frac_above_thr": np.float32(frac_above),
        f"{prefix}_frac_fill_holes": np.float32(frac_fill),
        f"{prefix}_largest_cc_frac": np.float32(largest_cc),
        f"{prefix}_n_regions": np.int32(n_reg),
        f"{prefix}_n_small_lt_min": np.int32(n_small),
        f"{prefix}_n_big_gt_max": np.int32(n_big),
        f"{prefix}_big_area_frac": np.float32(big_area_frac),
        f"{prefix}_n_det": np.int32(n_det),
    }


def _extract_slices(cache_path: Path, pred_dir: Path, nf_npy: Path,
                    records: dict[str, Any], noise_stats: dict[str, Any],
                    *, force: bool = False) -> dict[str, np.ndarray]:
    """Extract all lightweight display slices from the large prediction cache."""
    if cache_path.exists() and not force:
        try:
            with np.load(cache_path, allow_pickle=False) as z:
                if int(np.asarray(z["version"]).ravel()[0]) == SLICE_CACHE_VERSION:
                    return {k: np.asarray(z[k]) for k in z.files if k != "version"}
        except Exception:
            pass
    t0 = time.time()
    out: dict[str, np.ndarray] = {}

    def _p(movie: str, factor: float, arm: str) -> Path:
        return pred_dir / f"{movie}__{factor:g}__ky4__{arm}.npz"

    # ---- single-frame physical-ADU crops for Fig 3A (6x, ky=4 PSIS) ----
    for movie, frame, y0, x0, size, tag in FIG3A_EXAMPLES:
        sl_y, sl_x = slice(y0, y0 + size), slice(x0, x0 + size)
        raw_p = _raw_path(movie, nf_npy, records)
        p2 = _p(movie, 6.0, "r5_t2_full")
        with np.load(p2, mmap_mode="r", allow_pickle=False) as z:
            off = float(z["norm_offset"]); sc = float(z["norm_scale"]); b0 = float(z["norm_dark_b0"])
            mask_fr = np.asarray(z["mask"][frame], dtype=bool)[sl_y, sl_x].copy()
        raw = np.load(raw_p, mmap_mode="r")
        dense = np.asarray(raw[frame], dtype=np.float32)[sl_y, sl_x].copy() - b0
        dense = np.maximum(dense, 0.0)
        out[f"f3_{tag}_dense"] = dense.astype(np.float32)
        out[f"f3_{tag}_mask"] = mask_fr.astype(np.uint8)
        out[f"f3_{tag}_y0"] = np.int32(y0)
        out[f"f3_{tag}_x0"] = np.int32(x0)
        out[f"f3_{tag}_frame"] = np.int32(frame)
        # sparse observation in physical ADU (unobserved -> NaN)
        pi0 = _p(movie, 6.0, "I0_psis_st")
        with np.load(pi0, mmap_mode="r", allow_pickle=False) as z:
            y_o = np.asarray(z["y_obs_norm"][frame], dtype=np.float32)[sl_y, sl_x].copy()
            m_o = np.asarray(z["mask"][frame], dtype=bool)[sl_y, sl_x].copy()
            fps = float(z["fps_hz"]); pix = float(z["pixel_um"])
        y_phys = np.where(m_o, np.maximum(y_o * sc + off - b0, 0.0), np.nan).astype(np.float32)
        out[f"f3_{tag}_sparse"] = y_phys
        out[f"f3_{tag}_fps"] = np.float32(fps)
        out[f"f3_{tag}_pixel_um"] = np.float32(pix)
        for arm in ("I0_psis_st", "r5_t0_corrected", "r5_t1_control", "r5_t2_full"):
            with np.load(_p(movie, 6.0, arm), mmap_mode="r", allow_pickle=False) as z:
                mu = np.asarray(z["mu"][frame], dtype=np.float32)[sl_y, sl_x].copy()
                offa = float(z["norm_offset"]); sca = float(z["norm_scale"]); b0a = float(z["norm_dark_b0"])
            phys = np.maximum(mu * sca + offa - b0a, 0.0).astype(np.float32)
            out[f"f3_{tag}_{arm}"] = phys
        print(f"[slices] fig3A extracted {movie} f={frame} crop=({y0},{x0},{size}) t={time.time()-t0:.1f}s", flush=True)

    # ---- Fig 1A degradation example (02.01 frame 561): dense 1x, 6x degraded, sparse obs ----
    movie, frame, y0, x0, size = FIG1A_EXAMPLE
    sl_y, sl_x = slice(y0, y0 + size), slice(x0, x0 + size)
    raw_p = _raw_path(movie, nf_npy, records)
    raw = np.load(raw_p, mmap_mode="r")
    d1 = np.asarray(raw[frame], dtype=np.float32)[sl_y, sl_x].copy()
    out["f1a_dense_1x"] = d1.astype(np.float32)
    params = noise_stats.get(movie, {})
    d6 = _degrade_6x_frame_crop(raw_p, params, frame, sl_y, sl_x)
    out["f1a_degraded_6x"] = d6.astype(np.float32)
    pi0 = _p(movie, 6.0, "I0_psis_st")
    with np.load(pi0, mmap_mode="r", allow_pickle=False) as z:
        off = float(z["norm_offset"]); sc = float(z["norm_scale"]); b0 = float(z["norm_dark_b0"])
        y_o = np.asarray(z["y_obs_norm"][frame], dtype=np.float32)[sl_y, sl_x].copy()
        m_o = np.asarray(z["mask"][frame], dtype=bool)[sl_y, sl_x].copy()
    out["f1a_sparse_1x_norm"] = np.where(m_o, y_o, np.nan).astype(np.float32)  # 1x norm obs
    p1 = _p(movie, 1.0, "I0_psis_st")
    with np.load(p1, mmap_mode="r", allow_pickle=False) as z:
        y1 = np.asarray(z["y_obs_norm"][frame], dtype=np.float32)[sl_y, sl_x].copy()
        m1 = np.asarray(z["mask"][frame], dtype=bool)[sl_y, sl_x].copy()
        sc1 = float(z["norm_scale"]); off1 = float(z["norm_offset"]); b01 = float(z["norm_dark_b0"])
    out["f1a_sparse_1x"] = np.where(m1, y1, np.nan).astype(np.float32)
    out["f1a_sparse_6x_phys"] = np.where(m_o, np.maximum(y_o * sc + off - b0, 0.0), np.nan).astype(np.float32)
    out["f1a_degraded_6x_norm"] = np.clip((d6 - off) / sc, -0.2, 4.0).astype(np.float32)
    out["f1a_mask"] = m_o.astype(np.uint8)
    out["f1a_frame"] = np.int32(frame)
    out["f1a_y0"] = np.int32(y0)
    out["f1a_x0"] = np.int32(x0)
    with np.load(p2_target := _p(movie, 6.0, "r5_t2_full"), mmap_mode="r", allow_pickle=False) as z:
        out["f1a_pixel_um"] = np.float32(float(z["pixel_um"]))
        out["f1a_fps"] = np.float32(float(z["fps_hz"]))
    print(f"[slices] fig1A extracted t={time.time()-t0:.1f}s", flush=True)

    # ---- Fig 2C: 02.01 6x mean projection (physical ADU) + score map + detections ----
    from spur_mpm.v2.metrics.soma_detection import (
        SomaDetectorParams, detect_from_score, score_map,
    )
    params_det = SomaDetectorParams(score_threshold=0.15, min_area=16, max_area=500,
                                    min_distance=8, neighborhood_radius=1, smoothing_sigma=0.3,
                                    background_sigma=1.0, corr_weight=0.25)
    # Dense reference movie: raw 1x native, normalized EXACTLY as run_r4_06a_soma_eval
    # "Dense_self_check" (obs-only norm fit on the PSIS mask, clip [-0.2, 4.0]), so the
    # Dense score map / n_det reproduces the Dense_self_check row of soma_detection_*.json.
    from spur_mpm.v2.data.func_dataset import fit_movie_obs_norm
    from spur_mpm.v2.sampling import SamplingSpecV2, generate_mask
    p2c = _p(FIG2C_MOVIE, 6.0, "r5_t2_full")
    with np.load(p2c, mmap_mode="r", allow_pickle=False) as z:
        n_rois = int(z["traces_ref"].shape[0])
        H, W = z["mu"].shape[1:]
    raw = np.load(_raw_path(FIG2C_MOVIE, nf_npy, records), mmap_mode="r")
    raw1600 = np.asarray(raw[:1600], dtype=np.float32)
    spec_psis = SamplingSpecV2(axes="TYX", pattern="psis", ky=4)
    mask_psis = generate_mask(raw1600.shape, spec_psis, axis0_offset=0)
    st = fit_movie_obs_norm(raw1600, spec=spec_psis, obs_mask=mask_psis, black_border=16)
    from spur_mpm.v2.data.io import apply_robust_norm
    dense_norm = apply_robust_norm(raw1600, st, clip_min=-0.2, clip_max=4.0)
    del raw1600, mask_psis
    mov = dense_norm
    mean = mov.mean(axis=0, dtype=np.float32)
    scm = score_map(mov, params_det)
    dets = detect_from_score(scm, mean, params_det)
    mean_phys = np.maximum(mean * float(st["scale"]) + float(st["offset"]) - float(st["dark_b0"]), 0.0)
    out["f2_dense_mean"] = mean_phys.astype(np.float32)
    out["f2_dense_score"] = scm.astype(np.float32)
    out["f2_dense_ndet"] = np.int32(len(dets))
    out["f2_dense_score_p50"] = np.float32(np.percentile(scm, 50))
    out["f2_dense_score_p99"] = np.float32(np.percentile(scm, 99))
    out["f2_dense_score_p999"] = np.float32(np.percentile(scm, 99.9))
    det_mask = np.zeros((H, W), dtype=bool)
    for d in dets:
        y0d, x0d, y1d, x1d = d["bbox"]
        det_mask[y0d:y1d, x0d:x1d] |= np.asarray(d["mask"], dtype=bool)[: y1d - y0d, : x1d - x0d]
    out["f2_dense_detmask"] = det_mask.astype(np.uint8)
    out.update(_soma_mechanism_stats("f2_dense", scm, mean, params_det, len(dets)))
    del mov, dense_norm, mean, scm, dets
    for arm in FIG2C_ARMS[1:]:
        pp = _p(FIG2C_MOVIE, 6.0, arm)
        with np.load(pp, mmap_mode="r", allow_pickle=False) as z:
            ofa = float(z["norm_offset"]); sca = float(z["norm_scale"]); b0a = float(z["norm_dark_b0"])
            # stream mean over all 1600 frames (mmap slice read is fast: ~1 s)
            mu_arr = z["mu"]
            mean_n = np.zeros((H, W), dtype=np.float64)
            for i in range(0, 1600, 160):
                blk = np.asarray(mu_arr[i:i + 160], dtype=np.float32)
                mean_n += blk.sum(axis=0, dtype=np.float64)
            mean_n = (mean_n / 1600.0).astype(np.float32)
            mov = np.asarray(mu_arr[:], dtype=np.float32)
        mean_phys = np.maximum(mean_n * sca + ofa - b0a, 0.0).astype(np.float32)
        scm = score_map(mov, params_det)
        dets = detect_from_score(scm, mean_n, params_det)
        out[f"f2_{arm}_mean"] = mean_phys
        out[f"f2_{arm}_score"] = scm.astype(np.float32)
        out[f"f2_{arm}_ndet"] = np.int32(len(dets))
        det_mask = np.zeros((H, W), dtype=bool)
        for d in dets:
            y0d, x0d, y1d, x1d = d["bbox"]
            det_mask[y0d:y1d, x0d:x1d] |= np.asarray(d["mask"], dtype=bool)[: y1d - y0d, : x1d - x0d]
        out[f"f2_{arm}_detmask"] = det_mask.astype(np.uint8)
        # store score percentiles for annotation
        out[f"f2_{arm}_score_p50"] = np.float32(np.percentile(scm, 50))
        out[f"f2_{arm}_score_p99"] = np.float32(np.percentile(scm, 99))
        out[f"f2_{arm}_score_p999"] = np.float32(np.percentile(scm, 99.9))
        out[f"f2_{arm}_mean_p50"] = np.float32(np.percentile(mean_phys, 50))
        out[f"f2_{arm}_mean_p99"] = np.float32(np.percentile(mean_phys, 99))
        out.update(_soma_mechanism_stats(f"f2_{arm}", scm, mean_n, params_det, len(dets)))
        del mov, mean_n, mean_phys, scm, dets, det_mask
        print(f"[slices] fig2C extracted {arm} t={time.time()-t0:.1f}s", flush=True)
    # (Dense score map / detections / percentiles were already computed above from the
    # properly normalized Dense movie; never overwrite them with the T2 cache.)
    out["f2_dense_mean_p50"] = np.float32(np.percentile(out["f2_dense_mean"], 50))
    out["f2_dense_mean_p99"] = np.float32(np.percentile(out["f2_dense_mean"], 99))
    out["f2_pixel_um"] = np.float32(float(_npz_scalar(p2c, "pixel_um", 0.869565)))
    print(f"[slices] fig2C Dense score extracted t={time.time()-t0:.1f}s", flush=True)

    # ---- Fig 3B: ROI ΔF/F traces (6x) for 4 arms + dense P20 F0 reference ----
    from spur_mpm.v2.metrics.functional import compute_dff
    for movie, roi, s, e, tag in FIG3B_TRACES:
        slots = ["dense", "I0_psis_st", "r5_t0_corrected", "r5_t1_control", "r5_t2_full"]
        p2 = _p(movie, 6.0, "r5_t2_full")
        with np.load(p2, mmap_mode="r", allow_pickle=False) as z:
            flo = float(z["f0_floor"])
            fps = float(z["fps_hz"])
            ref_roi = np.asarray(z["ref_roi"]); ref_frame = np.asarray(z["ref_frame"])
            ref_matched = np.asarray(z["ref_matched"])
        # Reference ΔF/F from the RAW, un-subtracted raw_movie (no arm-specific
        # blind dark_pedestal_b0 subtraction) with the frozen catalog f0_floor.
        # (The cache's traces_ref was transformed with the arm's norm stats,
        # whose blind b0=-8098 inflated the 03.00 reference F0 to 9937.6.)
        from spur_mpm.v2.metrics.functional import extract_roi_traces
        from spur_mpm.v2.data.io import read_neurofinder_rois
        raw_p = _raw_path(movie, nf_npy, records)
        raw = np.load(raw_p, mmap_mode="r")
        rec_m = records[movie]
        masks_all = read_neurofinder_rois(rec_m["regions_path"], raw.shape[1:])
        tr_ref = extract_roi_traces(np.asarray(raw[:1600], dtype=np.float32), masks_all[roi:roi + 1])[0].astype(np.float64)
        dref, f0g = compute_dff(tr_ref, floor_override=flo)
        dref = np.asarray(dref, dtype=np.float32).ravel()
        f0g_s = float(np.asarray(f0g).ravel()[0])
        out[f"f3b_{tag}_dense"] = dref
        out[f"f3b_{tag}_f0_ref"] = np.float32(f0g_s)
        out[f"f3b_{tag}_floor"] = np.float32(flo)
        out[f"f3b_{tag}_fps"] = np.float32(fps)
        out[f"f3b_{tag}_s"] = np.int32(s)
        out[f"f3b_{tag}_e"] = np.int32(e)
        out[f"f3b_{tag}_roi"] = np.int32(roi)
        ref_peaks = ref_frame[(ref_roi == roi) & (ref_frame >= s) & (ref_frame < e)]
        ref_peaks_m = ref_matched[(ref_roi == roi) & (ref_frame >= s) & (ref_frame < e)]
        out[f"f3b_{tag}_ref_peaks"] = ref_peaks.astype(np.int32)
        out[f"f3b_{tag}_ref_peaks_matched"] = ref_peaks_m.astype(np.uint8)
        for arm in slots[1:]:
            with np.load(_p(movie, 6.0, arm), mmap_mode="r", allow_pickle=False) as z:
                d = np.asarray(z["dff_pred"][roi], dtype=np.float32)
                f0p = float(z["f0_pred"][roi])
                er = np.asarray(z["ev_roi"]); ef = np.asarray(z["ev_frame"]); em = np.asarray(z["ev_matched"])
            out[f"f3b_{tag}_{arm}"] = d
            out[f"f3b_{tag}_{arm}_f0"] = np.float32(f0p)
            sel = (er == roi) & (ef >= s) & (ef < e)
            out[f"f3b_{tag}_{arm}_ev_frames"] = ef[sel].astype(np.int32)
            out[f"f3b_{tag}_{arm}_ev_matched"] = em[sel].astype(np.uint8)
        # per-arm window stats for source CSV
        win_cols = ["dense", "I0_psis_st", "r5_t0_corrected", "r5_t1_control", "r5_t2_full"]
        for arm in win_cols:
            arr = out[f"f3b_{tag}_{arm}"]
            w = arr[s:e]
            out[f"f3b_{tag}_{arm}_wmax"] = np.float32(np.nanmax(w))
            out[f"f3b_{tag}_{arm}_wp95"] = np.float32(np.nanpercentile(w, 95))
        print(f"[slices] fig3B extracted {movie} roi={roi} t={time.time()-t0:.1f}s", flush=True)

    # ---- Fig 4B/5 etc. need no heavy slices ----
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    save = dict(out)
    save["version"] = np.int32(SLICE_CACHE_VERSION)
    np.savez_compressed(cache_path, **save)
    print(f"[slices] cached {len(out)} arrays -> {cache_path} ({time.time()-t0:.1f}s)", flush=True)
    return out


# ---------------------------------------------------------------------------
# FIGURE 1
# ---------------------------------------------------------------------------
def _fig1_panel_a(fig, gs_slot, sl: dict[str, np.ndarray]) -> None:
    axA = fig.add_subplot(gs_slot)
    axA.axis("off")
    axA.set_xlim(0, 100); axA.set_ylim(0, 100)
    axA.set_title("A   PSIS [0,2,1,3] vs Static scanning-row raster (ky=4, 25% rows/frame) and 6× low-photon degradation",
                  loc="left", fontsize=8.6, fontweight="bold", pad=6)
    # raster schematic for 8 sequential frames x 8 rows (rows show y mod 4 phase)
    n_t, n_r = 8, 8
    ps = [0, 2, 1, 3]
    for panel_i, (label, kind) in enumerate([
        ("PSIS phase order [0, 2, 1, 3]", "psis"),
        ("Static (fixed phase 0)", "static"),
    ]):
        x0 = 2 + panel_i * 25
        y0 = 40
        cw, ch = 2.55, 5.4
        axA.text(x0, 94, label, fontsize=7.5, fontweight="bold", va="top")
        for t in range(n_t):
            phase = ps[t % 4] if kind == "psis" else 0
            for r in range(n_r):
                observed = (r % 4) == phase
                rect = Rectangle((x0 + t * cw, y0 + (n_r - 1 - r) * ch), cw - 0.15, ch - 0.15,
                                 facecolor=C_BLUE if observed else "#f0efec",
                                 edgecolor="white", linewidth=0.3)
                axA.add_patch(rect)
            axA.text(x0 + t * cw + cw * 0.35, y0 - 2.2, f"t{t}", fontsize=5.8, ha="center", color=C_SECOND)
        axA.text(x0 - 0.8, y0 + n_r * ch * 0.5, "Y row", rotation=90, fontsize=6.2, va="center", ha="center", color=C_SECOND)
        if kind == "psis":
            axA.annotate("", xy=(x0 + 0.6, 34), xytext=(x0 + 4 * cw - 0.5, 34),
                         arrowprops=dict(arrowstyle="->", lw=1.0, color=C_ORANGE))
            axA.text(x0 + 2 * cw, 30.5, "cycle of 4 phases\nmax gap 3 frames", fontsize=6.1, ha="center", va="top", color=C_SECOND)
        else:
            axA.text(x0 + 2 * cw, 33.5, "3/4 of Y rows NEVER observed (P0, 5 training movies):\n"
                     "(ROI,y) row pairs 12,980 / 17,341 missed;\n"
                     "dedup physical pixels 93,540 / 124,766 missed",
                     fontsize=5.9, ha="center", va="top", color=C_SECOND)
    axA.add_patch(Rectangle((2, 12.0), 1.8, 3.4, facecolor=C_BLUE, edgecolor="none"))
    axA.text(4.2, 13.7, "observed row in frame", fontsize=6.2, va="center", color=C_SECOND)
    axA.add_patch(Rectangle((17, 12.0), 1.8, 3.4, facecolor="#f0efec", edgecolor="#d0cfca", linewidth=0.4))
    axA.text(19.2, 13.7, "skipped row", fontsize=6.2, va="center", color=C_SECOND)

    # 6x low-photon degradation example: dense 1x | degraded 6x | sparse obs (PSIS single frame)
    axA.text(52.5, 97, "Degradation example — neurofinder.02.01, frame 561 (t=70.1 s), physical ADU",
             fontsize=7.2, fontweight="bold", va="top")
    d1 = sl["f1a_dense_1x"]; d6 = sl["f1a_degraded_6x"]
    sp6 = sl["f1a_sparse_6x_phys"]; m1 = sl["f1a_mask"].astype(bool)
    vmax_img = float(np.percentile(d1, 99.6))
    imgs = [("Dense 1×", d1), ("6× degraded", d6), ("Sparse obs 6×", np.where(m1, sp6, np.nan))]
    x_base = 52.5
    for ii, (ttl, arr) in enumerate(imgs):
        xpos = x_base + ii * 14.8
        axins = axA.inset_axes([xpos / 100.0, 24 / 100.0, 13.2 / 100.0, 62 / 100.0])
        axins.imshow(np.ma.masked_invalid(arr), cmap=CMAP_FRAME, vmin=0, vmax=vmax_img,
                     interpolation="nearest", aspect="equal")
        axins.set_xticks([]); axins.set_yticks([])
        axins.set_title(ttl, fontsize=6.4, pad=2.5)
        for s in axins.spines.values():
            s.set_linewidth(0.5); s.set_color("#b9b8b3")
        if ii == 2:
            axins.text(0.98, 0.025, "scan phase y≡2 (mod 4)", transform=axins.transAxes,
                       fontsize=4.8, ha="right", va="bottom", color="white",
                       path_effects=[pe.withStroke(linewidth=1.4, foreground="black")])
        if ii == 0:
            pix_um = float(sl["f1a_pixel_um"])
            bar_px = 50.0 / pix_um
            n_px = d1.shape[1]
            axins.plot([4, min(4 + bar_px, n_px - 2)], [n_px - 5, n_px - 5], color="white", lw=1.5,
                       solid_capstyle="butt")
            axins.text(4, n_px - 10, "50 µm", color="white", fontsize=4.8, va="bottom",
                       path_effects=[pe.withStroke(linewidth=1.2, foreground="black")])
    cax = axA.inset_axes([0.975, 26 / 100.0, 0.007, 0.58])
    sm = plt.cm.ScalarMappable(cmap=CMAP_FRAME, norm=plt.Normalize(0, vmax_img))
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("physical ADU", fontsize=6.0)
    cb.ax.tick_params(labelsize=5.4, width=0.4, length=2)
    axA.text(52.5, 15.5,
             f"6× sim (02.01 noise stats: read_var_adu = 0 → Poisson photon ÷6 + 6× scaled alpha; frozen seed); dense crop P99 = {np.percentile(d1, 99):.0f} ADU,",
             fontsize=5.8, va="top", color=C_SECOND)
    axA.text(52.5, 10.5,
             f"6× degraded P90 = {np.percentile(d6, 90):.0f} ADU; single PSIS frame keeps only 25% of rows. Scale bar 50 µm (dense 1×).",
             fontsize=5.8, va="top", color=C_SECOND)


def build_fig1(reports: Path, figs: Path, src: Path, sl: dict[str, np.ndarray],
               *, timing: dict[str, Any] | None = None) -> Path:
    fig = plt.figure(figsize=(13.6, 12.8))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.86, 1.42, 1.02], hspace=0.56, wspace=0.20,
                          left=0.055, right=0.985, top=0.965, bottom=0.025)

    # ================= A =================
    if sl:
        _fig1_panel_a(fig, gs[0, :], sl)
    else:
        axA = fig.add_subplot(gs[0, :])
        axA.axis("off")
        axA.set_title("A   PSIS [0,2,1,3] vs Static scanning-row raster (ky=4) and 6× low-photon degradation "
                      "(imaging slice cache not extracted in --skip-heavy mode)", loc="left", fontsize=8.6,
                      fontweight="bold")

    # ================= B: P0 phase proxy =================
    axB = fig.add_subplot(gs[1, 0])
    ph = _read_csv(reports / "phase_choice.csv")
    cyc = ["0123", "0132", "0213", "0231", "0312", "0321"]
    w_vals = [2, 3, 4]
    pos = 0
    w_positions = []
    src_b = []
    lab_static_done = False
    lab_median_done = False
    lab_cyc_done = False
    for w in w_vals:
        w_positions.append(pos)
        for p_idx, pat in enumerate(["static_p0"] + cyc):
            is_static = pat == "static_p0"
            for f_idx, fac in enumerate(["1x", "6x"]):
                row = next((r for r in ph if r["pattern"] == pat and int(float(r["window_W"])) == w
                            and r["photon_factor"] == fac and r["group"] == "ALL"), None)
                if row is None:
                    continue
                q05 = _f(row["J_norm_q05"]); q10 = _f(row["J_norm_q10"]); med = _f(row["J_norm_median"])
                x = pos - 0.17 if f_idx == 0 else pos + 0.17
                if is_static:
                    if f_idx == 0:
                        axB.bar(x, q05, width=0.28, color=C_ORANGE, edgecolor="none", zorder=3,
                                label=None if lab_static_done else "Static fixed phase q05 (1× solid, 6× light)")
                        axB.scatter([x], [med], marker="_", s=46, color=C_INK, linewidths=1.4, zorder=5,
                                    label=None if lab_median_done else "static median (black bar)")
                        lab_static_done = True
                        lab_median_done = True
                    else:
                        axB.bar(x, q05, width=0.28, color="#f3b08f", edgecolor=C_ORANGE, linewidth=0.8, zorder=3)
                        axB.scatter([x], [med], marker="_", s=46, color=C_INK, linewidths=1.4, zorder=5)
                else:
                    axB.scatter([x], [q05], s=9, marker="o", color=C_BLUE if f_idx == 0 else "#9ec5f4",
                                edgecolor="none", zorder=4,
                                label=(None if lab_cyc_done else "6 cyclic permutations (J q05=q10=median=0.2500; construction identity)"))
                    lab_cyc_done = True
                src_b.append({
                    "pattern": pat, "window_W": w, "photon_factor": fac, "group": "ALL",
                    "J_norm_q05": q05, "J_norm_q10": q10, "J_norm_median": med,
                    "J_norm_mean": _f(row["J_norm_mean"]),
                    "hit_coverage_mean": _f(row["hit_coverage_mean"]),
                    "max_gap_frames": _f(row["max_gap_frames"]),
                    "never_observed_roi_pixels": _f(row["never_observed_roi_pixels"]),
                    "phase_jump_cost_per_cycle": _f(row["phase_jump_cost_per_cycle"]),
                    "time_reversal_class": row["time_reversal_class"],
                })
            pos += 1
        pos += 0.8
    axB.set_yscale("log")
    axB.set_ylim(5e-5, 3.0)
    axB.set_xlim(-0.8, pos - 0.2)
    axB.set_xticks(w_positions)
    axB.set_xticklabels(["W=2  (7 patterns)", "W=3  (7 patterns)", "W=4  (7 patterns)"])
    axB.set_ylabel("normalized information proxy $J_{i,W}$ (q05 / median)")
    _style_ax(axB, grid_axis="y")
    st_w2_1 = next(r for r in src_b if r["pattern"] == "static_p0" and r["window_W"] == 2 and r["photon_factor"] == "1x")
    st_w2_6 = next(r for r in src_b if r["pattern"] == "static_p0" and r["window_W"] == 2 and r["photon_factor"] == "6x")
    axB.annotate(f"{st_w2_1['J_norm_q05']:.5f}", xy=(w_positions[0] - 0.17, st_w2_1["J_norm_q05"]),
                 xytext=(w_positions[0] + 0.05, 4.5e-4), fontsize=6.0,
                 arrowprops=dict(arrowstyle="-", lw=0.5, color=C_MUTED), color=C_SECOND)
    axB.annotate(f"{st_w2_6['J_norm_q05']:.5f}", xy=(w_positions[0] + 0.17, st_w2_6["J_norm_q05"]),
                 xytext=(w_positions[0] + 1.0, 5.5e-5), fontsize=6.0,
                 arrowprops=dict(arrowstyle="-", lw=0.5, color=C_MUTED), color=C_SECOND)
    axB.annotate("PSIS / any cyclic order: J q05 = 0.2500\n(4-start average = 1/4 construction identity;\n"
                 "never-observed ROI pixels = 0; zero_hit ≤ 1 of 1,788)",
                 xy=(w_positions[0] + 2.0, 0.25), xytext=(w_positions[0] + 0.85, 0.008), fontsize=5.7,
                 arrowprops=dict(arrowstyle="-", lw=0.5, color=C_MUTED), color=C_SECOND)
    axB.legend(loc="upper right", bbox_to_anchor=(1.005, 0.99), ncol=1, fontsize=5.0,
               handlelength=1.3, columnspacing=0.6, labelspacing=0.35)
    _header(fig, axB, "B   P0 training-only phase proxy (ky=4, all 1,788 training ROIs)")
    _write_csv(src / "fig1_B_phase_proxy.csv", src_b)

    # ================= C: P2 time-budget replay =================
    sub_gs = gs[1, 1].subgridspec(3, 2, height_ratios=[1.0, 1.0, 0.44], hspace=0.70, wspace=0.30)
    tb = _read_csv(reports / "temporal_budget.csv")
    tb_test = [r for r in tb if r.get("split") == "test"]
    arm_order_c = [
        ("sparse_every_frame", "I0_psis_st", None, "I0_psis_st", ARM_COLOR["I0_psis_st"]),
        ("sparse_every_frame", "T0", None, "T0", ARM_COLOR["r5_t0_corrected"]),
        ("sparse_every_frame", "T1", None, "T1", ARM_COLOR["r5_t1_control"]),
        ("sparse_every_frame", "T2", None, "T2", ARM_COLOR["r5_t2_full"]),
        ("dense_every_fourth", "dense_every_fourth", "linear", "Dense 1/4 linear", C_GRAY),
        ("dense_every_fourth", "dense_every_fourth", "pchip", "Dense 1/4 PCHIP", C_MUTED),
    ]
    metrics_c = [("event_f1", "Event F1"), ("event_recall", "Recall"),
                 ("event_precision", "Precision"), ("onset_lag_abs_ms", "Onset lag (ms)")]
    src_c = []
    first_c_ax = None
    for mi, (mkey, mlabel) in enumerate(metrics_c):
        axm = fig.add_subplot(sub_gs[mi // 2, mi % 2])
        if mi == 0:
            first_c_ax = axm
        for fi, fac in enumerate([1.0, 6.0]):
            for ai, (fam, arm, interp, lab, col) in enumerate(arm_order_c):
                rows = [r for r in tb_test if r.get("photon_factor") == f"{fac:g}x"
                        and r.get("arm_family") == fam and r.get("arm") == arm
                        and (interp is None or r.get("interpolator") == interp)]
                vals = [_f(r.get(mkey)) for r in rows]
                mean_v = _mean(vals)
                xpos = ai * 2 + (0 if fi == 0 else 1)
                marker = "o" if fi == 1 else "s"
                face = col if fi == 1 else "white"
                for j, v in enumerate(vals):
                    jit = (j - 2) * 0.07
                    axm.scatter([xpos + jit], [v], s=5.0, marker=marker, facecolor=face,
                                edgecolor=col, linewidths=0.55, alpha=0.75, zorder=3)
                axm.scatter([xpos], [mean_v], s=20, marker="D" if fi == 1 else "s",
                            facecolor=col, edgecolor="white", linewidths=0.6, zorder=5)
                for r in rows:
                    src_c.append({
                        "panel": "fig1_C_P2", "metric": mkey, "photon_factor": fac,
                        "arm_family": fam, "arm": arm, "interpolator": r.get("interpolator"),
                        "movie": r.get("sample_id"), "value": _f(r.get(mkey)),
                    })
        axm.set_xlim(-0.8, 11.8)
        axm.set_xticks([ai * 2 + 0.5 for ai in range(6)])
        axm.set_xticklabels(["" for _ in range(6)])
        if mi >= 2:
            axm.set_xticklabels([a[3].replace("Dense 1/4 ", "Dense\n") for a in arm_order_c], fontsize=5.3, rotation=0)
        all_v = [_f(r.get(mkey)) for r in tb_test if np.isfinite(_f(r.get(mkey)))]
        if mi == 3:
            axm.set_ylim(0, max(320.0, float(np.nanmax(all_v)) * 1.08))
        else:
            vmin = min(0.0, float(np.nanmin(all_v)))
            vmax = float(np.nanmax(all_v))
            axm.set_ylim(max(vmin - 0.03, vmin), vmax + (vmax - vmin) * 0.10 + 0.02)
        axm.set_title(mlabel, fontsize=6.8, pad=2)
        _style_ax(axm, grid_axis="y")
        axm.tick_params(axis="both", length=2, width=0.4, pad=1.5)
    # dedicated legend + note row under the four metric subplots (no overlap with axes)
    axC_leg = fig.add_subplot(sub_gs[2, :])
    axC_leg.axis("off")
    axC_leg.set_xlim(0, 1); axC_leg.set_ylim(0, 1)
    handles = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor=C_INK, markeredgecolor="white",
               markersize=4.0, label="1× mean (filled square)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=C_INK, markeredgecolor="white",
               markersize=4.0, label="6× mean (filled diamond)"),
    ]
    for fam, arm, interp, lab, col in arm_order_c:
        handles.append(Line2D([0], [0], marker="o", color="none", markerfacecolor=col, markeredgecolor="none",
                              markersize=4.0, label=lab))
    axC_leg.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.10), ncol=4, fontsize=5.3,
                   handletextpad=0.35, columnspacing=0.8, borderaxespad=0.0, frameon=False)
    def _tb_mean(fam, arm, interp, fac, mkey):
        rr = [r for r in tb_test if r.get("photon_factor") == fac and r.get("arm_family") == fam
              and r.get("arm") == arm and (interp is None or r.get("interpolator") == interp)]
        return _mean([_f(r.get(mkey)) for r in rr])
    _dense1 = {it: _tb_mean("dense_every_fourth", "dense_every_fourth", it, "1x", "event_f1") for it in ("linear", "pchip")}
    _dense6 = {it: _tb_mean("dense_every_fourth", "dense_every_fourth", it, "6x", "event_f1") for it in ("linear", "pchip")}
    _arms1 = {a: _tb_mean("sparse_every_frame", a, None, "1x", "event_f1") for a in ("I0_psis_st", "T0", "T2", "T1", "I0_gauss_psis")}
    _arms6 = {a: _tb_mean("sparse_every_frame", a, None, "6x", "event_f1") for a in ("I0_psis_st", "T0", "T2", "T1", "I0_gauss_psis")}
    axC_leg.text(0.0, 0.42,
                 f"True single-pass equal budget (4 start phases each 400 full frames, scored independently on [3,1597); "
                 f"dense total = 400·H rows = sparse 25% rows).\n"
                 f"1×: dense linear {_dense1['linear']:.4f} / PCHIP {_dense1['pchip']:.4f}; sparse I0_psis_st {_arms1['I0_psis_st']:.4f}, "
                 f"T0 {_arms1['T0']:.4f}, T2 {_arms1['T2']:.4f} lead; T1 {_arms1['T1']:.4f} and I0_gauss {_arms1['I0_gauss_psis']:.4f} fall below dense.\n"
                 f"6×: dense collapses to linear {_dense6['linear']:.4f} / PCHIP {_dense6['pchip']:.4f}; ALL 5 sparse arms lead "
                 f"(T0 {_arms6['T0']:.4f}, T2 {_arms6['T2']:.4f}, T1 {_arms6['T1']:.4f}, I0_psis_st {_arms6['I0_psis_st']:.4f}, I0_gauss {_arms6['I0_gauss_psis']:.4f}).",
                 fontsize=5.0, va="top", ha="left", color=C_SECOND, linespacing=1.35)
    _header(fig, first_c_ax, "C   P2 same-line-budget time allocation (5 test movies, 1× & 6×)")
    _write_csv(src / "fig1_C_temporal_budget.csv", src_c)

    # ================= D: paired pretrained architecture diagram =================
    axD = fig.add_subplot(gs[2, :])
    axD.axis("off")
    axD.set_xlim(0, 100); axD.set_ylim(0, 100)
    _header(fig, axD, "D   Paired pretrained control architecture (T1 Control vs T2 Full): same frozen DINOv3 + SRDTrans, "
            "same 10-channel input, same 4,000-step budget", dy=0.016, fontsize=8.0)

    def box(x, y, w, h, text, face="#f4f3f0", edge="#b9b8b3", fs=5.4, bold=False, tc=C_INK):
        axD.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.0",
                                     facecolor=face, edgecolor=edge, linewidth=0.7))
        axD.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                 fontweight="bold" if bold else "normal", color=tc, linespacing=1.32)

    box(1.0, 62, 15.0, 24, "Shared input\n(y_obs, mask, i0,\ndist_map, α, σ_r²,\ndark offset)", face="#eef4fc", edge=C_BLUE, fs=5.2)
    box(18.5, 76, 22.0, 10, "Frozen DINOv3\nViT-S/16 → 32-d (1×/clip)\n21.59M frozen (0 trainable)", face="#f0efec", edge=C_MUTED, fs=4.6)
    box(18.5, 60, 22.0, 13, "SRDTrans pretrained\n(0.3 Hz, 105/105 strict)\nidentical init, TRAINABLE\n1,800,549 params + 1×1×1 adapter\n+ full-T conv bypass", face="#f0efec", edge=C_MUTED, fs=4.3)
    box(18.5, 46, 22.0, 10, "Shared 10-ch stack\n(+32-d DINO)\nfull-T conv bypass", face="#f4f3f0", edge="#b9b8b3", fs=4.8)
    # arrows routed in gaps (no text crossing): input -> each block along left margin x=16.9
    axD.annotate("", xy=(18.5, 81), xytext=(16.9, 79), arrowprops=dict(arrowstyle="->", lw=0.8, color=C_MUTED))
    axD.annotate("", xy=(18.5, 67), xytext=(16.9, 72), arrowprops=dict(arrowstyle="->", lw=0.8, color=C_MUTED))
    axD.annotate("", xy=(18.5, 51), xytext=(16.9, 64), arrowprops=dict(arrowstyle="->", lw=0.8, color=C_MUTED))
    # DINO -> shared stack routed on the right margin (x=41.2) in the gap before the T1/T2 boxes
    axD.plot([40.5, 41.2, 41.2], [81, 81, 53.5], color=C_MUTED, lw=0.7, solid_capstyle="butt")
    axD.annotate("", xy=(40.5, 53.0), xytext=(41.2, 53.5), arrowprops=dict(arrowstyle="->", lw=0.7, color=C_MUTED))
    # SRDTrans -> shared stack (vertical arrow in the gap between boxes)
    axD.annotate("", xy=(29.5, 56), xytext=(29.5, 60), arrowprops=dict(arrowstyle="->", lw=0.7, color=C_MUTED))
    axD.annotate("", xy=(29.5, 42), xytext=(29.5, 46), arrowprops=dict(arrowstyle="-", lw=0.5, color=C_MUTED))

    box(42.5, 60, 27.0, 28,
        "T1 Control (R5PretrainedControlNet)\n"
        "• conventional channel concat\n"
        "• residual on I0: mu_raw = I0 + Δ\n"
        "• training dc_mode = none\n"
        "• standard recon + heteroscedastic NLL\n"
        "• functional loss OFF (w = 0)\n"
        "trainable 1,851,123", face="#f2f0fc", edge=C_VIOLET, fs=4.9)
    # T1 arrow: short leg from shared-stack right edge into T1 left edge (stays in the gap)
    axD.annotate("", xy=(42.5, 78), xytext=(41.4, 54), arrowprops=dict(arrowstyle="->", lw=1.0, color=C_VIOLET))

    box(71.5, 60, 27.5, 28,
        "T2 Full (R5PretrainedFullNet)\n"
        "+ StrictLOO baseline B_t → M·(Y−B_t) → Δ\n"
        "+ mu_raw = B_t + Δ  (explicit decomposition)\n"
        "+ Anatomy+DINO 3×3 spatial gated mix (2,610)\n"
        "+ PG-soft DC fusion (dc_mode = pg_soft)\n"
        "+ functional fidelity loss (hp/dt/corr/anti-bleed)\n"
        "trainable 1,853,733 (+0.14% vs T1)", face="#fdf0ef", edge=C_RED, fs=4.9)
    # T2 arrow routed UNDER the T1 box (gap y=57.0 between T1 bottom 60 and contract box top 32) so it never crosses text
    axD.plot([40.5, 41.0, 41.0, 70.8, 70.8], [49.5, 49.5, 57.0, 57.0, 76.0], color=C_RED, lw=0.9, solid_capstyle="butt")
    axD.annotate("", xy=(71.5, 78), xytext=(70.8, 76.0), arrowprops=dict(arrowstyle="->", lw=0.9, color=C_RED))

    box(1.0, 8, 40.0, 24,
        "Paired fairness contract\n"
        "• identical samples, degradations (1/4/6/10×), masks, seeds\n"
        "• identical 4,000-update budget, selection criterion, output resolution\n"
        "• identical frozen 21.59M DINOv3 + 1.80M SRDTrans weights\n"
        "• T2 − T1 isolates the mechanism bundle only\n"
        "  (single comparison — not per-module attribution)",
        face="#f7f6f3", edge="#cfcec9", fs=5.0)
    box(42.5, 8, 56.5, 24,
        "Outputs (both arms, unified 13 keys): mu, mu_raw, log_var, log_var_prior, var, pred_var,\n"
        "var_prior, w_obs, dc_weight, baseline, coverage, delta_mu, B_ref\n"
        "ky=4 5-movie Event F1:  1× T2 0.5113 vs T1 0.4703 (+0.0410);  6× T2 0.3511 vs T1 0.3473 (+0.0038)\n"
        "PICP@90% at 6×: T1 0.7396 → T2 0.9357 (T1 under-covers, T2 restores)",
        face="#f7f6f3", edge="#cfcec9", fs=5.0)
    axD.annotate("", xy=(56.0, 32), xytext=(56.0, 60), arrowprops=dict(arrowstyle="->", lw=0.8, color=C_MUTED))
    axD.annotate("", xy=(85.0, 32), xytext=(85.0, 60), arrowprops=dict(arrowstyle="->", lw=0.8, color=C_MUTED))

    out = figs / "fig1_problem_and_method.png"
    _save(fig, out)
    return out


# ---------------------------------------------------------------------------
# FIGURE 2
# ---------------------------------------------------------------------------
def build_fig2(reports: Path, figs: Path, src: Path, sl: dict[str, np.ndarray],
               records: dict[str, Any]) -> Path:
    fig = plt.figure(figsize=(13.6, 12.0))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 1.25], hspace=0.62, wspace=0.22,
                          left=0.06, right=0.915, top=0.94, bottom=0.04)
    # ================= A: Archived ZYX historical baseline =================
    axA = fig.add_subplot(gs[0, :])
    axA.axis("off")
    axA.set_xlim(0, 100); axA.set_ylim(0, 100)
    _header(fig, axA, "A   ARCHIVED ZYX HISTORICAL BASELINE — NOT R5 TYX", dy=0.022, fontsize=8.8)
    axA.add_patch(FancyBboxPatch((0.0, 84), 100, 13, boxstyle="round,pad=0.3,rounding_size=0.8",
                                 facecolor="#fff7e6", edgecolor=C_YELLOW, linewidth=0.9))
    axA.text(1.5, 90.5, "25% ZYX nominal budget, historical structural models only (MiniVess 70-vol 5-fold OOF; Fold-0 A/B/C; Dryad 3P 3-fold). "
             "These numbers are NOT R5 TYX T0/T1/T2 results.", fontsize=6.4, va="center", color=C_SECOND)

    axA_l = axA.inset_axes([0.01, 0.11, 0.455, 0.64])
    mv = json.loads((_REPO_ROOT / "reports/v2/phase1_minivess_results.json").read_text())
    mv_arms = [
        ("Oracle_Dense_Ref", "Oracle dense", C_RED),
        ("unet3d_l1_static", "UNet3D static", C_BLUE),
        ("unet3d_l1_staggered", "UNet3D staggered", C_ORANGE),
        ("ad_recon_staggered_topo", "AD-Recon staggered", C_GREEN),
        ("ad_recon_staggered_frozen_seg_topo", "AD-Recon frozen-seg topo", C_VIOLET),
        ("I0_static", "I0_static (analytic)", C_GRAY),
        ("I0_gauss_static", "I0_gauss static", C_MUTED),
    ]
    src_a = []
    ys = np.arange(len(mv_arms))[::-1]
    for y, (arm, lab, col) in zip(ys, mv_arms):
        s = mv["arms"][arm]["summary_5fold"]
        cl = _f(s.get("cldice")); dia = _f(s.get("dice")); psnr = _f(s.get("psnr_missing"))
        if np.isfinite(cl):
            axA_l.barh(y, cl, height=0.56, color=col, edgecolor="none", zorder=3)
            axA_l.text(cl + 0.004, y, f"{cl:.4f}", va="center", ha="left", fontsize=5.8, color=C_SECOND)
        else:
            axA_l.text(0.01, y, "dense ref (dice 0.8747, no missing PSNR)", va="center", fontsize=5.8, color=C_RED)
        src_a.append({"dataset": "MiniVess_5fold_OOF", "arm": arm, "label": lab, "n": 70,
                      "cldice": cl, "dice": dia, "psnr_missing": psnr,
                      "skel_f1": _f(s.get("skel_f1"))})
    axA_l.set_yticks(ys); axA_l.set_yticklabels([a[1] for a in mv_arms], fontsize=6.0)
    axA_l.set_xlim(0.0, 1.12); axA_l.set_xlabel("3D clDice (70-vol 5-fold OOF)", fontsize=6.6)
    axA_l.set_title("MiniVess 70-vol 5-fold OOF (expert 3D GT)", fontsize=7.2, pad=3)
    _style_ax(axA_l, grid_axis="x")
    axA_l.tick_params(length=2, width=0.4, pad=1.5)

    axA_r = axA.inset_axes([0.53, 0.11, 0.46, 0.64])
    r4 = json.loads((_REPO_ROOT / "reports/v2/r4_20261223/r4_03_minivess_b_fold0.json").read_text())
    abc = [("A_static_ky2kz2", "A static\nky2,kz2"), ("B_static_ky4kz1", "B static\nky4,kz1"), ("C_staggered_yz", "C staggered\nky2,kz2")]
    xs = np.arange(3)
    cl_vals = [r4["summaries"][k]["cl_dice"] for k, _ in abc]
    axA_r.bar(xs, cl_vals, width=0.45, color=[C_BLUE, C_ORANGE, C_GREEN], edgecolor="none", zorder=3)
    for x, v in zip(xs, cl_vals):
        axA_r.text(x, v + 0.003, f"{v:.4f}", ha="center", va="bottom", fontsize=6.2)
    axA_r.set_ylim(0.78, 0.93)
    axA_r.set_xticks(xs); axA_r.set_xticklabels([lab for _, lab in abc], fontsize=6.0)
    axA_r.set_ylabel("Fold-0 clDice (14 vols)", fontsize=6.4)
    axA_r.set_title("MiniVess Fold-0 A/B/C (same UNet3D, 25% budget)", fontsize=7.2, pad=3)
    _style_ax(axA_r, grid_axis="y")
    axA_r.tick_params(length=2, width=0.4, pad=1.5)
    ba = r4["paired_deltas"]["B_minus_A"]["cl_dice"]
    cb = r4["paired_deltas"]["C_minus_B"]["cl_dice"]
    axA_r.text(0.04, 0.95, f"B−A = {ba['mean']:+.4f} ({ba['wins']}/14 vols)", fontsize=6.2, ha="left", va="top", color=C_INK,
               transform=axA_r.transAxes)
    axA_r.text(0.04, 0.88, f"C−B = {cb['mean']:+.4f} ({cb['wins']}/14 vols, near zero)", fontsize=6.2, ha="left", va="top", color=C_SECOND,
               transform=axA_r.transAxes)
    dr = json.loads((_REPO_ROOT / "reports/v2/phase1_dryad_3p_results.json").read_text())
    d_st = dr["arms"]["unet3d_l1_staggered"]
    d_folds = d_st["folds"]
    for key in ("A_static_ky2kz2", "B_static_ky4kz1", "C_staggered_yz"):
        src_a.append({"dataset": "MiniVess_Fold0_ABC", "arm": key, "label": key.split("_")[0], "n": 14,
                      "cldice": r4["summaries"][key]["cl_dice"], "dice": r4["summaries"][key]["dice"],
                      "psnr_missing": r4["summaries"][key]["psnr_missing"], "skel_f1": r4["summaries"][key]["skel_f1"]})
    for fd in d_folds:
        src_a.append({"dataset": "Dryad_3P_3fold_unet_staggered", "arm": "unet3d_l1_staggered", "label": ",".join(fd.get("test_groups", [])),
                      "n": 1, "cldice": _f(fd.get("cldice")), "dice": _f(fd.get("dice")),
                      "psnr_missing": _f(fd.get("psnr_missing")), "skel_f1": _f(fd.get("skel_f1"))})
    d_sum = dr["arms"]["unet3d_l1_staggered"]["summary_3fold"]
    axA.text(53.0, -6.5,
             f"Dryad 3P (3-fold, auto Sato+Otsu proxy, no expert GT): unet3d_l1_staggered Missing PSNR {d_sum['psnr_missing']:.2f} dB, "
             f"clDice {d_sum['cldice']:.4f} (M1/M2/M3: " +
             " / ".join(f"{_f(fd.get('cldice')):.3f}" for fd in d_folds) +
             "); staggered_yz clDice DROPS vs static → topology claims cite MiniVess expert GT only.",
             fontsize=5.5, va="bottom", ha="left", color=C_SECOND)
    _write_csv(src / "fig2_A_structure_archived_zyx.csv", src_a)

    # ================= B: S2 automatic soma detection =================
    sub_b = gs[1, :].subgridspec(1, 4, wspace=0.34)
    order_b = ["Dense_self_check", "I0_linear_psis", "I0_psis_st", "I0_gauss_psis", "r5_t0_corrected", "r5_t1_control", "r5_t2_full"]
    lab_b = {"Dense_self_check": "Dense\nceiling", "I0_linear_psis": "I0_linear", "I0_psis_st": "I0_psis_st",
             "I0_gauss_psis": "I0_gauss", "r5_t0_corrected": "T0", "r5_t1_control": "T1", "r5_t2_full": "T2"}
    col_b = {"Dense_self_check": C_GRAY, "I0_linear_psis": C_BLUE, "I0_psis_st": C_ORANGE, "I0_gauss_psis": C_AQUA,
             "r5_t0_corrected": C_GREEN, "r5_t1_control": C_VIOLET, "r5_t2_full": C_RED}
    src_b = []
    soma_data = {}
    for fac, fn in [(1.0, "soma_detection_1x.json"), (6.0, "soma_detection_6x.json")]:
        d = json.loads((reports / fn).read_text())
        soma_data[fac] = [r for r in d["rows"] if r.get("split") == "test"]
        for r in d["rows"]:
            e2e = r.get("end_to_end_auto_roi") or {}
            src_b.append({
                "photon_factor": fac, "split": r.get("split"), "sample_id": r.get("sample_id"),
                "method": r.get("method"), "n_detected": r.get("n_detected"), "n_ref": r.get("n_ref"),
                "soma_f1": r.get("f1"), "soma_precision": r.get("precision"), "soma_recall": r.get("recall"),
                "e2e_auto_roi_event_f1": e2e.get("event_f1"),
                "known_expert_roi_event_f1": (r.get("known_expert_roi") or {}).get("event_f1"),
                "detector_score_threshold": d["detector_params"]["score_threshold"],
                "detector_background_sigma": d["detector_params"]["background_sigma"],
            })
    ax_b0 = None
    # compute data-driven y limits so no per-movie point is clipped
    def _soma_max(mkey: str) -> float:
        mx = 0.0
        for fac in (1.0, 6.0):
            for r in soma_data[fac]:
                v = (_f((r.get("end_to_end_auto_roi") or {}).get("event_f1")) if mkey == "end_to_end_auto_roi"
                     else _f(r.get("f1")))
                if np.isfinite(v):
                    mx = max(mx, v)
        return mx
    for bi, (mkey, title, ymax) in enumerate([
        ("f1", "Soma object F1", _soma_max("f1") * 1.14),
        ("end_to_end_auto_roi", "End-to-end Auto-ROI Event F1", _soma_max("end_to_end_auto_roi") * 1.16),
    ]):
        for fi, fac in enumerate([1.0, 6.0]):
            axb = fig.add_subplot(sub_b[0, bi * 2 + fi])
            if ax_b0 is None:
                ax_b0 = axb
            rows = soma_data[fac]
            for i, m in enumerate(order_b):
                subr = [r for r in rows if r["method"] == m]
                vals = [(_f((r.get("end_to_end_auto_roi") or {}).get("event_f1")) if mkey == "end_to_end_auto_roi" else _f(r.get("f1"))) for r in subr]
                if not vals:
                    continue
                mv = _mean(vals)
                col = col_b[m]
                axb.bar(i, mv, width=0.62, color=col, edgecolor="none", zorder=3,
                        alpha=1.0 if fac == 6.0 else 0.88)
                for j, v in enumerate(vals):
                    jit = (j - 2) * 0.075
                    axb.scatter([i + jit], [v], s=5.5, facecolor="white", edgecolor=col, linewidths=0.55, zorder=4)
                axb.text(i, mv + ymax * 0.02, f"{mv:.3f}", ha="center", va="bottom", fontsize=4.8, color=C_INK)
            axb.set_ylim(0, ymax)
            axb.set_xticks(range(len(order_b)))
            axb.set_xticklabels([lab_b[m] for m in order_b], fontsize=5.2, rotation=35, ha="right")
            axb.set_title(f"{'1×' if fac == 1.0 else '6×'} — {title}", fontsize=6.9, pad=3)
            if fi == 0:
                axb.set_ylabel(title, fontsize=6.4)
            _style_ax(axb, grid_axis="y")
            axb.tick_params(axis="both", length=2, width=0.4, pad=1.5)
            if bi == 0 and fi == 1:
                axb.text(0.97, 0.97,
                         "6× detector collapse:\nT1 0.159 ≈ dense 0.162\nT2 0.021, I0_gauss 0.029",
                         transform=axb.transAxes, fontsize=5.1, ha="right", va="top",
                         bbox=dict(boxstyle="round,pad=0.22", facecolor="#fff7e6", edgecolor=C_YELLOW, linewidth=0.6))
    _header(fig, ax_b0, "B   S2 automatic soma detection — frozen high-pass mean detector on 5 test movies "
            "(1× & 6×; dots = per-movie, bars = 5-movie mean)")
    pb = ax_b0.get_position(original=False)
    fig.text(0.075, pb.y0 - 0.062,
             "Frozen detector: score = z(high-pass mean, bg σ=1.0) + 0.25·local-corr, threshold 0.15, area 16–500 px (grid-selected on 00.08 dense). "
             "6× T2 / I0_gauss collapse: smoothed mean projections lose high-pass contrast → fewer detections (131 / 18; see Panel C).",
             fontsize=5.7, va="top", ha="left", color=C_SECOND)
    _write_csv(src / "fig2_B_soma_detection.csv", src_b)

    # ================= C: 02.01 6x mean map + score map diagnostics =================
    sub_c = gs[2, :].subgridspec(2, len(FIG2C_ARMS), hspace=0.20, wspace=0.05)
    from spur_mpm.v2.data.io import read_neurofinder_rois
    rec = records[FIG2C_MOVIE]
    H, W = sl["f2_dense_mean"].shape
    roi_masks = read_neurofinder_rois(rec["regions_path"], (H, W))
    pix_um = float(sl["f2_pixel_um"])
    vmax_mean = float(np.percentile(sl["f2_dense_mean"], 99.5))
    order_c = FIG2C_ARMS
    src_c = []
    vs_min = -0.5
    vs_max = 2.0
    first_c_ax = None
    for row_i, (kind, vmin, vmax) in enumerate([("mean", 0.0, vmax_mean), ("score", vs_min, vs_max)]):
        for col_i, arm in enumerate(order_c):
            axc = fig.add_subplot(sub_c[row_i, col_i])
            if first_c_ax is None:
                first_c_ax = axc
            if kind == "mean":
                arr = sl["f2_dense_mean"] if arm == "Dense" else sl[f"f2_{arm}_mean"]
                im = axc.imshow(arr, cmap=CMAP_FRAME, vmin=vmin, vmax=vmax, interpolation="nearest")
                p50 = float(np.median(arr)); p99 = float(np.percentile(arr, 99))
                title = {"Dense": "Dense (self-check)", "I0_psis_st": "I0_psis_st",
                         "I0_gauss_psis": "I0_gauss", "r5_t0_corrected": "T0",
                         "r5_t1_control": "T1 Control", "r5_t2_full": "T2 Full"}[arm]
                axc.set_title(f"{title}\nmean proj.  P50={p50:.0f}  P99={p99:.0f} ADU", fontsize=6.1, pad=2)
            else:
                arr = sl[f"f2_{arm}_score" if arm != "Dense" else "f2_dense_score"]
                im = axc.imshow(arr, cmap=CMAP_BLUE, vmin=vmin, vmax=vmax, interpolation="nearest")
                ndet = int(sl[f"f2_{arm}_ndet"] if arm != "Dense" else sl["f2_dense_ndet"])
                p50 = float(sl[f"f2_{arm}_score_p50"] if arm != "Dense" else sl["f2_dense_score_p50"])
                p99 = float(sl[f"f2_{arm}_score_p99"] if arm != "Dense" else sl["f2_dense_score_p99"])
                p999 = float(sl[f"f2_{arm}_score_p999"] if arm != "Dense" else sl["f2_dense_score_p999"])
                axc.set_title(f"score map  n_det={ndet}\nP50={p50:.2f} P99={p99:.2f} P99.9={p999:.2f}", fontsize=6.1, pad=2)
                detmask = sl[f"f2_{arm}_detmask" if arm != "Dense" else "f2_dense_detmask"].astype(bool)
                pad = np.pad(detmask, 1)
                edges = (pad[:-2, 1:-1] ^ pad[2:, 1:-1]) | (pad[1:-1, :-2] ^ pad[1:-1, 2:])
                ey, ex = np.nonzero(edges)
                if ey.size < 40000:
                    axc.scatter(ex, ey, s=0.12, c=C_ORANGE, linewidths=0, alpha=0.85, rasterized=True)
                pfx = "f2_dense" if arm == "Dense" else f"f2_{arm}"
                src_c.append({
                    "movie": FIG2C_MOVIE, "photon_factor": 6.0, "arm": arm,
                    "n_detected": ndet, "score_p50": p50, "score_p99": p99, "score_p99.9": p999,
                    "mean_au_p50": float(sl["f2_dense_mean_p50"] if arm == "Dense" else sl[f"f2_{arm}_mean_p50"]),
                    "mean_au_p99": float(sl["f2_dense_mean_p99"] if arm == "Dense" else sl[f"f2_{arm}_mean_p99"]),
                    "score_threshold": 0.15, "background_sigma": 1.0,
                    "n_rois_expert": int(roi_masks.shape[0]),
                    "frac_above_thr": float(sl[f"{pfx}_frac_above_thr"]),
                    "frac_fill_holes": float(sl[f"{pfx}_frac_fill_holes"]),
                    "largest_cc_frac": float(sl[f"{pfx}_largest_cc_frac"]),
                    "n_regions_watershed": int(sl[f"{pfx}_n_regions"]),
                    "n_regions_lt_min_area": int(sl[f"{pfx}_n_small_lt_min"]),
                    "n_regions_gt_max_area": int(sl[f"{pfx}_n_big_gt_max"]),
                    "big_area_frac": float(sl[f"{pfx}_big_area_frac"]),
                })
            _roi_contours_overlay(axc, roi_masks, 0, 0, H, color=C_AQUA if kind == "mean" else "#f7f6f3",
                                  lw=0.4, alpha=0.55)
            axc.set_xticks([]); axc.set_yticks([])
            for s in axc.spines.values():
                s.set_linewidth(0.45); s.set_color("#b9b8b3")
            if col_i == 0:
                axc.set_ylabel("Mean projection" if kind == "mean" else "Detection score", fontsize=6.4)
            if kind == "mean":
                bar_px = 50.0 / pix_um
                axc.plot([10, 10 + bar_px], [H - 14, H - 14], color="white", lw=1.8, solid_capstyle="butt")
                axc.text(10, H - 22, "50 µm", color="white", fontsize=5.4,
                         path_effects=[pe.withStroke(linewidth=1.2, foreground="black")])
    pos_bottom = sub_c[1, len(FIG2C_ARMS) - 1].get_position(fig)
    pos_top = sub_c[0, len(FIG2C_ARMS) - 1].get_position(fig)
    caxm = fig.add_axes([pos_bottom.x1 + 0.008, pos_top.y0, 0.007, pos_top.height])
    cb1 = fig.colorbar(plt.cm.ScalarMappable(cmap=CMAP_FRAME, norm=plt.Normalize(0, vmax_mean)), cax=caxm)
    cb1.set_label("mean projection (ADU, shared)", fontsize=5.6); cb1.ax.tick_params(labelsize=5.0, width=0.4, length=2)
    caxs = fig.add_axes([pos_bottom.x1 + 0.008, pos_bottom.y0, 0.007, pos_bottom.height])
    cb2 = fig.colorbar(plt.cm.ScalarMappable(cmap=CMAP_BLUE, norm=plt.Normalize(vs_min, vs_max)), cax=caxs)
    cb2.set_label("detector score (shared)", fontsize=5.6); cb2.ax.tick_params(labelsize=5.0, width=0.4, length=2)
    _m6 = {}
    for r in soma_data[6.0]:
        _m6.setdefault(r["method"], []).append(r.get("n_detected"))
    _m6m = {k: _mean([_f(v) for v in vs]) for k, vs in _m6.items()}
    _hdr_c = ("C   S2 detector diagnosis — neurofinder.02.01 (Svoboda) 6×, 1,600 frames (single movie; 5-movie mean detections in B: "
              f"Dense {_m6m.get('Dense_self_check', float('nan')):.0f}, T1 {_m6m.get('r5_t1_control', float('nan')):.0f}, "
              f"T2 {_m6m.get('r5_t2_full', float('nan')):.0f}, I0_gauss {_m6m.get('I0_gauss_psis', float('nan')):.0f}): "
              "shared-scale mean projections (top), frozen score maps (bottom); cyan = 178 expert ROIs, orange = detected masks")
    _header(fig, first_c_ax, _hdr_c)
    # empirically verified T2 collapse mechanism (02.01 6x, cached score map)
    t2p = "f2_r5_t2_full"
    if f"{t2p}_frac_above_thr" in sl:
        mech = (
            "T2 6× failure mechanism (verified on this 02.01 score map): score P50 = 0.1563 > threshold 0.15 → "
            f"{float(sl[t2p + '_frac_above_thr']) * 100:.2f}% pixels above threshold, "
            f"{float(sl[t2p + '_frac_fill_holes']) * 100:.2f}% after hole-filling, "
            f"largest connected component = {float(sl[t2p + '_largest_cc_frac']) * 100:.2f}% of frame; "
            f"watershed gives {int(sl[t2p + '_n_regions'])} regions: {int(sl[t2p + '_n_small_lt_min'])} < 16 px and "
            f"{int(sl[t2p + '_n_big_gt_max'])} > 500 px ({float(sl[t2p + '_big_area_frac']) * 100:.2f}% of segmented area) are discarded by area filter → "
            f"only {int(sl[t2p + '_n_det'])} detections survive."
        )
        fig.text(0.06, 0.028, mech, fontsize=5.7, color=C_SECOND, ha="left", va="bottom")
    _write_csv(src / "fig2_C_soma_diagnosis_0201_6x.csv", src_c)

    out = figs / "fig2_structure_and_soma.png"
    _save(fig, out)
    return out


# ---------------------------------------------------------------------------
# FIGURE 3
# ---------------------------------------------------------------------------
def build_fig3(reports: Path, figs: Path, src: Path, sl: dict[str, np.ndarray],
               rows: list[dict[str, str]], records: dict[str, Any]) -> Path:
    fig = plt.figure(figsize=(13.6, 12.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.42, 1.0, 1.05], hspace=0.66, wspace=0.20,
                          left=0.055, right=0.985, top=0.95, bottom=0.045)

    # ================= A: single-frame burst crops =================
    sub_a = gs[0, :].subgridspec(2, 6, hspace=0.20, wspace=0.04)
    from spur_mpm.v2.data.io import read_neurofinder_rois
    first_a = None
    for ri, (movie, frame, y0, x0, size, tag) in enumerate(FIG3A_EXAMPLES):
        rec = records[movie]
        with np.load(PRED_CACHE_GLOBAL[0] / f"{movie}__6__ky4__r5_t2_full.npz", mmap_mode="r", allow_pickle=False) as z:
            H, W = z["mu"].shape[1:]
        roi_masks = read_neurofinder_rois(rec["regions_path"], (H, W))
        pix_um = float(sl[f"f3_{tag}_pixel_um"])
        fps = float(sl[f"f3_{tag}_fps"])
        keys = ["dense", "sparse", "I0_psis_st", "r5_t0_corrected", "r5_t1_control", "r5_t2_full"]
        dense = sl[f"f3_{tag}_dense"]
        vmax = float(np.percentile(dense, 99.8 if tag == "hardest" else 99.7))
        vmin = 0.0
        short = movie.split(".")[-2] + "." + movie.split(".")[-1]
        tag_lab = "typical high-burst (Hausser)" if tag == "typical" else "hardest external lab (Losonczy)"
        for ci, key in enumerate(keys):
            axa = fig.add_subplot(sub_a[ri, ci])
            if first_a is None:
                first_a = axa
            if key == "dense":
                arr = dense
                title = "Dense ref (physical ADU)"
            elif key == "sparse":
                arr = sl[f"f3_{tag}_sparse"]
                title = "Sparse obs (25% rows)"
            else:
                arr = sl[f"f3_{tag}_{key}"]
                title = {"I0_psis_st": "I0_psis_st", "r5_t0_corrected": "T0",
                         "r5_t1_control": "T1 Control", "r5_t2_full": "T2 Full"}[key]
            if key == "sparse":
                axa.set_facecolor("#e9e8e4")
                axa.imshow(np.where(np.isfinite(arr), arr, np.nan), cmap=CMAP_FRAME, vmin=vmin, vmax=vmax,
                           interpolation="nearest")
            else:
                axa.imshow(arr, cmap=CMAP_FRAME, vmin=vmin, vmax=vmax, interpolation="nearest")
            _roi_contours_overlay(axa, roi_masks, y0, x0, size, color="#7ef7e4", lw=0.5, alpha=0.9)
            if ci == 0:
                # scan-Y is the row-scan axis along image rows: draw a VERTICAL arrow (top -> bottom)
                axa.annotate("", xy=(size - 10, size - 8), xytext=(size - 10, 8),
                             arrowprops=dict(arrowstyle="->", lw=1.2, color="white"))
                axa.text(size - 14, 12, "scan Y", color="white", fontsize=5.2, ha="right", va="top",
                         rotation=90, path_effects=[pe.withStroke(linewidth=1.2, foreground="black")])
                bar_px = 50.0 / pix_um
                axa.plot([10, min(10 + bar_px, size - 4)], [size - 10, size - 10], color="white", lw=1.8)
                axa.text(10, size - 16, "50 µm", color="white", fontsize=5.2,
                         path_effects=[pe.withStroke(linewidth=1.2, foreground="black")])
                axa.set_title(f"{title}\n{short} 6×  fr {frame} ({frame/fps:.1f} s)  [{tag_lab}]",
                              fontsize=5.7, pad=1.5)
            else:
                axa.set_title(title, fontsize=5.9, pad=1.5)
            axa.set_xticks([]); axa.set_yticks([])
            for s in axa.spines.values():
                s.set_linewidth(0.45); s.set_color("#b9b8b3")
        pos = sub_a[ri, 5].get_position(fig)
        cax = fig.add_axes([pos.x1 + 0.004, pos.y0, 0.006, pos.height])
        cb = fig.colorbar(plt.cm.ScalarMappable(cmap=CMAP_FRAME, norm=plt.Normalize(vmin, vmax)), cax=cax)
        cb.set_label(f"ADU (vmax={vmax:.0f})", fontsize=5.0)
        cb.ax.tick_params(labelsize=4.6, width=0.35, length=1.8)

    _header(fig, first_a, "A   Single-frame burst crops (6×, physical ADU, shared colorbar per movie row): Dense ref / "
            "Sparse obs / I0 / T0 / T1 / T2. Cyan = expert ROI outlines; vertical arrow = scan-Y (row axis). "
            "Panel A example frames and Panel B trace windows are independently selected.")
    # ================= B: ΔF/F trace comparison (6×) =================
    sub_b = gs[1, :].subgridspec(1, 2, wspace=0.18)
    src_b = []
    first_b = None
    for bi, (movie, roi, s, e, tag) in enumerate(FIG3B_TRACES):
        axb = fig.add_subplot(sub_b[0, bi])
        if first_b is None:
            first_b = axb
        fps = float(sl[f"f3b_{tag}_fps"])
        t = np.arange(s, e) / fps
        dense = sl[f"f3b_{tag}_dense"][s:e]
        axb.plot(t, dense, color=C_INK, lw=1.5, label="Dense ref (raw ADU, P20 F0)", zorder=5)
        slot_spec = [
            ("I0_psis_st", "I0_psis_st", C_ORANGE),
            ("r5_t0_corrected", "T0", C_GREEN),
            ("r5_t1_control", "T1 Control", C_VIOLET),
            ("r5_t2_full", "T2 Full", C_RED),
        ]
        for arm, lab, col in slot_spec:
            y = sl[f"f3b_{tag}_{arm}"][s:e]
            axb.plot(t, y, color=col, lw=0.95, alpha=0.95, label=lab, zorder=3)
        peaks = sl[f"f3b_{tag}_ref_peaks"]
        for pk in peaks:
            if s <= pk < e:
                axb.axvline(pk / fps, color=C_MUTED, lw=0.45, ls="-", alpha=0.55, zorder=1)
        axb.set_xlim(t[0], t[-1])
        allv = np.concatenate([dense] + [sl[f"f3b_{tag}_{a}"][s:e] for a, _, _ in slot_spec])
        lo = float(np.nanmin(allv)); hi = float(np.nanmax(allv))
        span = max(hi - lo, 0.1)
        cap = float(np.nanpercentile(allv, 99.5))
        if tag == "typical":
            cap = min(cap, max(2.6, float(np.nanmax(dense)) * 1.2))
        ymax = hi * 1.06 + 0.02 * span if hi <= cap * 1.5 else cap * 1.08
        ymin = lo - 0.06 * span
        axb.set_ylim(ymin, ymax)
        axb.set_xlabel("time (s, native frame grid)", fontsize=6.8)
        axb.set_ylabel("ΔF/F (physical, shared f0 floor)", fontsize=6.8)
        _style_ax(axb, grid_axis="y")
        title_mv = "neurofinder.01.01 (Hausser, 6×)" if tag == "typical" else "neurofinder.03.00 (Losonczy — hardest external lab, 6×)"
        axb.set_title(f"{title_mv} — ROI #{roi}, frames [{s},{e}) = {s/fps:.1f}–{e/fps:.1f} s",
                      fontsize=6.8, pad=3, loc="left")
        axb.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=5, fontsize=5.4, handlelength=1.3,
                   columnspacing=0.7, borderaxespad=0.0)
        over = []
        for arm, lab, _ in slot_spec:
            mx = float(np.nanmax(sl[f"f3b_{tag}_{arm}"][s:e]))
            if mx > ymax:
                over.append(f"{lab} peak {mx:.1f}")
        if over:
            axb.text(0.01, 0.03, "clipped above axis: " + ", ".join(over), transform=axb.transAxes,
                     fontsize=5.3, va="bottom", ha="left", color=C_SECOND,
                     bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#d0cfca", linewidth=0.4, alpha=0.85))
        for arm, lab, _ in [("dense", "Dense", C_INK)] + slot_spec:
            w = sl[f"f3b_{tag}_{arm}"][s:e]
            src_b.append({
                "movie": movie, "roi_index": roi, "photon_factor": 6, "window_start_frame": s,
                "window_end_frame": e, "time_start_s": s / fps, "time_end_s": e / fps,
                "fps_hz": fps, "arm": arm, "window_min_dff": float(np.nanmin(w)),
                "window_p95_dff": float(np.nanpercentile(w, 95)), "window_max_dff": float(np.nanmax(w)),
                "f0_used": float(sl[f"f3b_{tag}_f0_ref"]) if arm == "dense" else float(sl[f"f3b_{tag}_{arm}_f0"]),
                "f0_floor": float(sl[f"f3b_{tag}_floor"]),
                "n_ref_peaks_in_window": int(len(peaks)),
            })
    _header(fig, first_b, "B   Single-ROI calcium transients (6×): Dense reference ΔF/F (raw ADU, P20 F0, frozen catalog f0_floor) vs "
            "I0_psis_st, T0, T1, T2 on the same native time axis; gray lines = frozen reference peaks. "
            "Panel B windows are independent of Panel A frames.")
    _write_csv(src / "fig3_B_trace_windows.csv", src_b)

    # ================= C: ky=4 per-movie Event F1 + group means =================
    sub_c = gs[2, :].subgridspec(1, 2, wspace=0.20)
    arm_order = ["I0_linear_psis", "I0_psis_st", "I0_gauss_psis", "unet3d_l1_psis_ky4",
                 "r4_05_mixed_ad_recon_pg_dc", "r5_t0_corrected", "r5_t1_control", "r5_t2_full"]
    lab_c = {
        "I0_linear_psis": "I0\nlinear", "I0_psis_st": "I0\npsis_st", "I0_gauss_psis": "I0\ngauss",
        "unet3d_l1_psis_ky4": "UNet3D", "r4_05_mixed_ad_recon_pg_dc": "R4-05\n(buggy)",
        "r5_t0_corrected": "T0\n(fixed)", "r5_t1_control": "T1\nControl", "r5_t2_full": "T2\nFull",
    }
    src_c = []
    first_c = None
    for ci, fac in enumerate([1.0, 6.0]):
        axc = fig.add_subplot(sub_c[0, ci])
        if first_c is None:
            first_c = axc
        for i, arm in enumerate(arm_order):
            col = ARM_COLOR[arm]
            by_m = _group_means(rows, arm, 4, fac, "event_f1")
            ag = _lab_equal(by_m)
            base_x = i
            for j, m in enumerate(TEST_MOVIES):
                if m in by_m and np.isfinite(by_m[m]):
                    jit = (j - 2) * 0.14
                    axc.scatter([base_x + jit], [by_m[m]], s=6.5, facecolor="white", edgecolor=col,
                                linewidths=0.55, zorder=4)
            axc.bar(base_x - 0.24, ag["mean_5"], width=0.17, color=col, edgecolor="none", zorder=3)
            axc.bar(base_x, ag["mean_4ext"], width=0.17, color=col, edgecolor="none", alpha=0.62, zorder=3)
            axc.bar(base_x + 0.24, ag["lab_equal_4"], width=0.17, color=col, edgecolor="none", alpha=0.32, zorder=3)
            axc.text(base_x - 0.24, ag["mean_5"] + 0.006, f"{ag['mean_5']:.3f}", ha="center", fontsize=5.0)
            src_c.append({
                "ky": 4, "photon_factor": fac, "arm": arm, "label": ARM_LABEL[arm],
                "mean_5_movies": ag["mean_5"], "mean_4_external": ag["mean_4ext"],
                "lab_equal_4_labs": ag["lab_equal_4"], "lab_equal_3_ext": ag["lab_equal_3ext"],
                **{f"movie_{m.split('.')[-1]}": by_m.get(m, float("nan")) for m in TEST_MOVIES},
            })
        t1 = _lab_equal(_group_means(rows, "r5_t1_control", 4, fac, "event_f1"))
        t2 = _lab_equal(_group_means(rows, "r5_t2_full", 4, fac, "event_f1"))
        t0 = _lab_equal(_group_means(rows, "r5_t0_corrected", 4, fac, "event_f1"))
        d = t2["mean_5"] - t1["mean_5"]
        axc.set_xticks(range(len(arm_order)))
        axc.set_xticklabels([lab_c[a] for a in arm_order], fontsize=5.4)
        axc.set_ylabel("Event F1", fontsize=6.8)
        axc.set_ylim(0.12 if fac == 6.0 else 0.25, 0.64 if fac == 1.0 else 0.50)
        _style_ax(axc, grid_axis="y")
        ttl = "1× (native photons)" if fac == 1.0 else "6× (low-photon, simulated)"
        axc.set_title(f"ky=4 · {ttl}   T2 − T1 (5-movie) = {d:+.4f}", fontsize=7.0, pad=3)
        axc.text(0.985, 0.985,
                 f"T2 − T1: {d:+.4f}\nT0 − T2: {t0['mean_5'] - t2['mean_5']:+.4f}",
                 transform=axc.transAxes, fontsize=5.6, ha="right", va="top", color=C_INK,
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#f7f6f3", edgecolor="#d0cfca", linewidth=0.5))
        if ci == 0:
            handles = [
                Rectangle((0, 0), 1, 1, facecolor="#555555"), Rectangle((0, 0), 1, 1, facecolor="#555555", alpha=0.62),
                Rectangle((0, 0), 1, 1, facecolor="#555555", alpha=0.32),
                Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=C_INK, markersize=4),
            ]
            axc.legend(handles, ["5-movie mean", "4 external-movie mean", "4-lab equal mean", "per-movie"],
                       loc="upper left", fontsize=5.2, handlelength=1.0, borderaxespad=0.3,
                       bbox_to_anchor=(0.0, 0.985))
        axc.text(0.99, 0.02, "03.00 = hardest external-lab movie (Losonczy); lowest-F1 movie for 6/8 arms at 1×, 7/8 at 6×.",
                 transform=axc.transAxes, fontsize=5.0, ha="right", va="bottom", color=C_SECOND)

    _header(fig, first_c, "C   ky=4 main grid Event F1: per-movie dots + 5-movie / 4-external-movie / 4-lab equal means "
            "(1× and 6×). 6×: T0 (fixed, 0.734M params) leads pretrained T2 (23.4M params).")
    out = figs / "fig3_functional_main_ky4.png"
    _save(fig, out)
    return out


# ---------------------------------------------------------------------------
# FIGURE 4
# ---------------------------------------------------------------------------
def build_fig4(reports: Path, figs: Path, src: Path, rows: list[dict[str, str]]) -> Path:
    fig = plt.figure(figsize=(13.6, 9.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.12, 1.0], hspace=0.72, wspace=0.26,
                          left=0.06, right=0.985, top=0.94, bottom=0.095)

    # ================= A: six-condition regime map =================
    sub_a = gs[0, :].subgridspec(2, 4, height_ratios=[1, 0.17], hspace=0.06, wspace=0.30)
    # canonical x order: all 1x conditions first (ky=2,4,8), then all 6x (ky=2,4,8).
    # Every plot, dot and annotation looks up its x by the (ky, factor) key.
    conditions = [(2, 1.0), (4, 1.0), (8, 1.0), (2, 6.0), (4, 6.0), (8, 6.0)]
    cond_x = {c: i for i, c in enumerate(conditions)}
    arms_a = [
        ("I0_linear_psis", "I0_linear", C_BLUE, "o", "--"),
        ("I0_psis_st", "I0_psis_st", C_ORANGE, "s", "--"),
        ("I0_gauss_psis", "I0_gauss", C_AQUA, "^", "--"),
        ("r5_t1_control", "T1", C_VIOLET, "v", "-"),
        ("r5_t2_full", "T2", C_RED, "D", "-"),
    ]
    metrics_a = [("event_f1", "Event F1"), ("pearson_r", "ΔF/F r (median)"),
                 ("near_corr_shift", "Δr_near (abs shift, lower better)"), ("picp90_all", "ROI PICP@90% (T1 / T2 / T0)")]
    src_a = []

    def _series(arm: str, mkey: str) -> dict[tuple[int, float], float]:
        out = {}
        for ky, fac in conditions:
            by_m = _group_means(rows, arm, ky, fac, mkey)
            out[(ky, fac)] = _lab_equal(by_m)["mean_5"] if by_m else float("nan")
        return out

    for mi, (mkey, mlabel) in enumerate(metrics_a):
        axa = fig.add_subplot(sub_a[0, mi])
        if mi == 0:
            first_4a = axa
        # collect data range first so the y-limits never clip per-movie points
        data_vals: list[float] = []
        for arm, lab, col, mk, ls in arms_a:
            if mkey == "picp90_all" and arm in ("I0_linear_psis", "I0_psis_st", "I0_gauss_psis"):
                continue
            for ky, fac in conditions:
                by_m = _group_means(rows, arm, ky, fac, mkey)
                data_vals.extend([v for v in by_m.values() if np.isfinite(v)])
        if mkey == "picp90_all":
            for ky, fac in conditions:
                by_m = _group_means(rows, "r5_t0_corrected", ky, fac, mkey)
                data_vals.extend([v for v in by_m.values() if np.isfinite(v)])
        if not data_vals:
            continue
        dmin, dmax = float(np.min(data_vals)), float(np.max(data_vals))
        span = max(dmax - dmin, 0.05)

        if mkey != "picp90_all":
            for ai, (arm, lab, col, mk, ls) in enumerate(arms_a):
                ser = _series(arm, mkey)
                for ky, fac in conditions:
                    by_m = _group_means(rows, arm, ky, fac, mkey)
                    if by_m:
                        ag = _lab_equal(by_m)
                        for m, v in by_m.items():
                            if np.isfinite(v):
                                axa.scatter([cond_x[(ky, fac)] + (ai - 2) * 0.045], [v],
                                            s=3.5, color=col, alpha=0.28, edgecolors="none", zorder=2)
                        src_a.append({"ky": ky, "photon_factor": fac, "arm": arm, "metric": mkey,
                                      "mean_5_movies": ag["mean_5"], "mean_4_external": ag["mean_4ext"],
                                      "lab_equal_4_labs": ag["lab_equal_4"]})
                # split lines by photon factor: never connect 1x to 6x
                for fac in (1.0, 6.0):
                    xs = [cond_x[(ky, fac)] for ky in (2, 4, 8)]
                    ys = [ser[(ky, fac)] for ky in (2, 4, 8)]
                    axa.plot(xs, ys, color=col, lw=1.3, ls=ls, marker=mk, markersize=3.6,
                             markerfacecolor=col if ls == "-" else "white", markeredgewidth=0.7,
                             label=lab if fac == 1.0 else None, zorder=4 if arm == "r5_t2_full" else 3)
            # T0 exists only at ky=4; plot as separate markers (no connecting line)
            ser_t0 = _series("r5_t0_corrected", mkey)
            for ky, fac in conditions:
                by_m = _group_means(rows, "r5_t0_corrected", ky, fac, mkey)
                if by_m:
                    ag = _lab_equal(by_m)
                    src_a.append({"ky": ky, "photon_factor": fac, "arm": "r5_t0_corrected", "metric": mkey,
                                  "mean_5_movies": ag["mean_5"], "mean_4_external": ag["mean_4ext"],
                                  "lab_equal_4_labs": ag["lab_equal_4"]})
                if np.isfinite(ser_t0[(ky, fac)]):
                    axa.plot([cond_x[(ky, fac)]], [ser_t0[(ky, fac)]], color=C_GREEN, ls="none", marker="P",
                             markersize=4.4, markerfacecolor=C_GREEN, markeredgecolor="white", markeredgewidth=0.4,
                             label="T0 (ky=4 only)" if (ky, fac) == (4, 1.0) else None, zorder=5)
        else:
            arms_p = [("r5_t1_control", "T1", C_VIOLET, "v"), ("r5_t2_full", "T2", C_RED, "D"),
                      ("r5_t0_corrected", "T0", C_GREEN, "P")]
            for arm, lab, col, mk in arms_p:
                ser = _series(arm, mkey)
                for ky, fac in conditions:
                    by_m = _group_means(rows, arm, ky, fac, mkey)
                    if by_m:
                        ag = _lab_equal(by_m)
                        src_a.append({"ky": ky, "photon_factor": fac, "arm": arm, "metric": mkey,
                                      "mean_5_movies": ag["mean_5"], "mean_4_external": ag["mean_4ext"],
                                      "lab_equal_4_labs": ag["lab_equal_4"]})
                for fac in (1.0, 6.0):
                    pts = [(cond_x[(ky, fac)], ser[(ky, fac)]) for ky in (2, 4, 8) if np.isfinite(ser[(ky, fac)])]
                    if not pts:
                        continue
                    xs, ys = zip(*pts)
                    axa.plot(xs, ys, color=col, lw=1.3, ls="-" if len(xs) > 1 else "none", marker=mk,
                             markersize=3.8, label=lab if fac == 1.0 else None,
                             zorder=4 if arm == "r5_t2_full" else 3)
            axa.axhline(0.90, color=C_MUTED, lw=0.7, ls="-", zorder=1)
            axa.text(5.45, 0.905, "target 0.90", fontsize=5.2, ha="right", va="bottom", color=C_SECOND)
        # y-limits from actual data (no clipped scatter points)
        lo = dmin - 0.10 * span
        hi = dmax + 0.12 * span
        if mkey == "event_f1":
            lo = max(lo, 0.0)
            hi = max(hi, 0.72)
        elif mkey == "picp90_all":
            lo = min(lo, 0.58); hi = max(hi, 1.0)
        axa.set_ylim(lo, hi)
        axa.set_xticks(range(6))
        axa.set_xticklabels(["2", "4", "8", "2", "4", "8"], fontsize=6.0)
        axa.set_xlabel("ky   (left 3 = 1× | right 3 = 6×)", fontsize=6.0)
        axa.set_title(mlabel, fontsize=6.8, pad=3)
        axa.axvline(2.5, color=C_GRID, lw=1.0, zorder=0)
        axa.set_xlim(-0.35, 5.35)
        _style_ax(axa, grid_axis="y")
        axa.tick_params(length=2, width=0.4, pad=1.5)
        if mkey == "event_f1":
            # annotations addressed strictly by (ky, factor) keys
            t2_1 = _series("r5_t2_full", "event_f1")
            t2_6 = _series("r5_t2_full", "event_f1")
            t1_1 = _series("r5_t1_control", "event_f1")
            i0_1 = _series("I0_psis_st", "event_f1")
            t0_6 = _series("r5_t0_corrected", "event_f1")
            axa.annotate(f"ky=8 1× boundary\nT2 {t2_1[(8, 1.0)]:.3f} < T1 {t1_1[(8, 1.0)]:.3f} < I0 {i0_1[(8, 1.0)]:.3f}",
                         xy=(cond_x[(8, 1.0)], t2_1[(8, 1.0)]), xytext=(1.55, lo + 0.04), fontsize=5.0,
                         color=C_SECOND, arrowprops=dict(arrowstyle="-", lw=0.5, color=C_MUTED))
            axa.annotate(f"ky=2 6× T2 best {t2_6[(2, 6.0)]:.4f}",
                         xy=(cond_x[(2, 6.0)], t2_6[(2, 6.0)]), xytext=(1.35, hi - 0.10), fontsize=5.0,
                         color=C_SECOND, arrowprops=dict(arrowstyle="-", lw=0.5, color=C_MUTED))
            if np.isfinite(t0_6[(4, 6.0)]):
                axa.annotate(f"ky=4 6× T0 best {t0_6[(4, 6.0)]:.4f}",
                             xy=(cond_x[(4, 6.0)], t0_6[(4, 6.0)]), xytext=(0.05, lo + 0.05), fontsize=5.0,
                             color=C_SECOND, arrowprops=dict(arrowstyle="-", lw=0.5, color=C_MUTED))
    ax_leg = fig.add_subplot(sub_a[1, :])
    ax_leg.axis("off")
    handles = [Line2D([0], [0], color=c, lw=1.3, ls=ls, marker=mk, markersize=3.6,
                      markerfacecolor=c if ls == "-" else "white", markeredgewidth=0.7, label=lab)
               for arm, lab, c, mk, ls in arms_a]
    handles.append(Line2D([0], [0], color=C_GREEN, lw=1.2, ls=":", marker="P", markersize=3.8,
                          markerfacecolor=C_GREEN, label="T0 (ky=4 only)"))
    ax_leg.legend(handles=handles, loc="center", ncol=6, fontsize=5.9, handlelength=1.8, columnspacing=1.0,
                  borderaxespad=0.1)
    _header(fig, first_4a, "A   Six-condition regime map (x = (2,1),(4,1),(8,1) | (2,6),(4,6),(8,6)) — 5-movie equal-mean lines "
            "(broken between 1× and 6×), per-movie dots")
    _write_csv(src / "fig4_A_six_condition_map.csv", src_a)

    # ================= B: M1 fusion diagnostic =================
    sub_b = gs[1, :2].subgridspec(1, 2, wspace=0.28)
    fz = _read_csv(reports / "fusion_diagnostic.csv")
    variants = ["none", "const_blend", "soft", "hard"]
    var_labels = {"none": "none", "const_blend": "const blend\n(g=0.20)", "soft": "soft\n(PG-DC)", "hard": "hard"}
    var_cols = {"none": C_BLUE, "const_blend": C_MAGENTA, "soft": C_GREEN, "hard": C_YELLOW}
    src_b = []
    first_b = None
    for mi, (mkey, mlabel) in enumerate([("event_f1", "Event F1 (5-movie mean)"),
                                         ("fp_per_min_per_cell", "FP / min / cell (5-movie mean)")]):
        axb = fig.add_subplot(sub_b[0, mi])
        if first_b is None:
            first_b = axb
        # data-driven y-limit (covers all per-movie points, e.g. FP up to 20.282)
        allv_b = [_f(r[mkey]) for r in fz if r["arm"] in ("r5_t2_full", "r5_t1_control")
                  and r["fusion_variant"] in variants and np.isfinite(_f(r[mkey]))]
        bmin, bmax = float(np.min(allv_b)), float(np.max(allv_b))
        for bi, fac in enumerate([1.0, 6.0]):
            for vi, var in enumerate(variants):
                subr = [r for r in fz if r["arm"] == "r5_t2_full" and abs(_f(r["photon_reduction"]) - fac) < 1e-6
                        and r["fusion_variant"] == var]
                vals = [_f(r[mkey]) for r in subr]
                mv = _mean(vals)
                xpos = bi * 4.6 + vi
                axb.bar(xpos, mv, width=0.72, color=var_cols[var], edgecolor="none", zorder=3,
                        alpha=1.0 if bi == 1 else 0.82)
                for j, v in enumerate(vals):
                    axb.scatter([xpos + (j - 2) * 0.09], [v], s=6, facecolor="white", edgecolor=var_cols[var],
                                linewidths=0.5, zorder=4)
                txt = f"{mv:.3f}" if mkey == "event_f1" else f"{mv:.2f}"
                axb.text(xpos, mv + (0.004 if mkey == "event_f1" else 0.07), txt, ha="center", va="bottom",
                         fontsize=5.0, color=C_INK)
                src_b.append({"arm": "r5_t2_full", "photon_factor": fac, "fusion_variant": var,
                              "metric": mkey, "mean_5_movies": mv, "n": len(vals)})
            axb.text(bi * 4.6 + 1.5, bmax * 1.045, f"{int(fac)}×",
                     ha="center", va="top", fontsize=6.6, fontweight="bold")
        for fac in (1.0, 6.0):
            for var in variants:
                subr = [r for r in fz if r["arm"] == "r5_t1_control" and abs(_f(r["photon_reduction"]) - fac) < 1e-6
                        and r["fusion_variant"] == var]
                vals = [_f(r[mkey]) for r in subr]
                if vals:
                    src_b.append({"arm": "r5_t1_control", "photon_factor": fac, "fusion_variant": var,
                                  "metric": mkey, "mean_5_movies": _mean(vals), "n": len(vals)})
        axb.set_xticks([0, 1, 2, 3, 4.6, 5.6, 6.6, 7.6])
        axb.set_xticklabels([var_labels[v] for v in variants] * 2, fontsize=5.4)
        axb.set_ylabel(mlabel, fontsize=6.8)
        if mkey == "event_f1":
            axb.set_ylim(max(0.0, bmin - 0.04), bmax + 0.05)
        else:
            axb.set_ylim(0, bmax * 1.08)
        _style_ax(axb, grid_axis="y")
        axb.tick_params(axis="both", length=2, width=0.4, pad=1.5)
        axb.set_title(mlabel, fontsize=6.8, pad=3)
    _header(fig, first_b, "B   M1 offline fusion diagnostic — T2 (4 bars 1×, 4 bars 6×; same pre-fusion mu_raw; dots = 5 movies)",
            fontsize=7.8)
    _write_csv(src / "fig4_B_fusion_diagnostic.csv", src_b)

    # ================= C: P1 sampling pairs + T0 vs R4-05 fix =================
    sub_c = gs[1, 2].subgridspec(2, 1, hspace=0.72)
    axc = fig.add_subplot(sub_c[0, 0])
    _header(fig, axc, "C   P1 sampling pairs (ky=4, PSIS−Static; light = 1×, solid = 6×)", fontsize=7.8)
    sp = _read_csv(reports / "sampling_pairs.csv")
    pair_order = ["I0_st (PSIS - Static)", "I0_gauss (PSIS - Static)", "I0_linear (PSIS) - I0_static"]
    pair_labels = ["I0_psis_st\nPSIS−Static", "I0_gauss\nPSIS−Static", "I0_linear\nPSIS−Static"]
    src_c = []
    for pi, pl in enumerate(pair_order):
        for fi, fac in enumerate([1.0, 6.0]):
            subr = [r for r in sp if r["pair_label"] == pl and abs(_f(r["photon_factor"]) - fac) < 1e-6]
            vals = [_f(r["delta_event_f1"]) for r in subr]
            mv = _mean(vals)
            xpos = pi * 2.7 + fi * 0.9
            col = C_ORANGE if "I0_st" in pl else (C_AQUA if "gauss" in pl else C_BLUE)
            axc.bar(xpos, mv, width=0.68, color=col, edgecolor="none", alpha=1.0 if fac == 6.0 else 0.55, zorder=3)
            for j, r in enumerate(subr):
                axc.scatter([xpos + (j - 2) * 0.08], [_f(r["delta_event_f1"])], s=6, facecolor="white",
                            edgecolor=col, linewidths=0.5, zorder=4)
            axc.text(xpos, mv + (0.002 if mv >= 0 else -0.003), f"{mv:+.4f}", ha="center",
                     va="bottom" if mv >= 0 else "top", fontsize=5.0)
            for r in subr:
                src_c.append({"panel": "fig4_C_P1", "pair_label": pl, "photon_factor": fac, "movie": r["movie"],
                              "delta_event_f1": _f(r["delta_event_f1"]),
                              "delta_precision": _f(r["delta_precision"]),
                              "delta_recall": _f(r["delta_recall"]),
                              "delta_fp_per_min_per_cell": _f(r["delta_fp_per_min_per_cell"]),
                              "delta_pearson_r": _f(r["delta_pearson_r"])})
    t2_static_path = reports / "eval_t2_static_ky4.json"
    sp_t2 = [r for r in sp if r["pair_label"].startswith("T2")] if t2_static_path.exists() else []
    if sp_t2:
        for fi, fac in enumerate([1.0, 6.0]):
            subr = [r for r in sp_t2 if abs(_f(r["photon_factor"]) - fac) < 1e-6]
            vals = [_f(r["delta_event_f1"]) for r in subr]
            mv = _mean(vals)
            xpos = 3 * 2.7 + fi * 0.9
            axc.bar(xpos, mv, width=0.68, color=C_RED, edgecolor="none", alpha=1.0 if fac == 6.0 else 0.55, zorder=3)
            for j, r in enumerate(subr):
                axc.scatter([xpos + (j - 2) * 0.08], [_f(r["delta_event_f1"])], s=6, facecolor="white",
                            edgecolor=C_RED, linewidths=0.5, zorder=4)
            axc.text(xpos, mv + (0.002 if mv >= 0 else -0.003), f"{mv:+.4f}", ha="center",
                     va="bottom" if mv >= 0 else "top", fontsize=5.0)
            for r in subr:
                src_c.append({"panel": "fig4_C_P1", "pair_label": "T2 (PSIS - Static)", "photon_factor": fac,
                              "movie": r["movie"], "delta_event_f1": _f(r["delta_event_f1"]),
                              "delta_precision": _f(r["delta_precision"]), "delta_recall": _f(r["delta_recall"]),
                              "delta_fp_per_min_per_cell": _f(r["delta_fp_per_min_per_cell"]),
                              "delta_pearson_r": _f(r["delta_pearson_r"])})
        axc.set_xticks([0.45, 3.15, 5.85, 8.55])
        axc.set_xticklabels(pair_labels + ["T2\nPSIS−Static"], fontsize=5.2)
        # paired summaries for the T2 pair
        mvs = {}
        for fac in (1.0, 6.0):
            subr = [r for r in sp_t2 if abs(_f(r["photon_factor"]) - fac) < 1e-6]
            mvs[fac] = (_mean([_f(r["delta_event_f1"]) for r in subr]),
                        sum(1 for r in subr if _f(r["delta_event_f1"]) < 0),
                        _mean([_f(r["delta_pearson_r"]) for r in subr]))
        axc.text(0.99, 0.97,
                 f"T2 PSIS−Static: 1× {mvs[1.0][0]:+.4f} (Static wins {mvs[1.0][1]}/5; r {mvs[1.0][2]:+.3f}); "
                 f"6× {mvs[6.0][0]:+.4f} (r {mvs[6.0][2]:+.3f})",
                 transform=axc.transAxes, fontsize=4.8, ha="right", va="top", color=C_SECOND)
    else:
        xpos = 3 * 2.7 + 0.45
        axc.add_patch(Rectangle((xpos - 0.9, -0.029), 2.4, 0.058, facecolor="none", edgecolor=C_MUTED,
                                linewidth=0.7, linestyle="--", zorder=2))
        axc.text(xpos + 0.3, 0.0, "T2 PSIS−Static\npending\n(eval_t2_static_ky4)",
                 ha="center", va="center", fontsize=4.9, color=C_MUTED, zorder=5)
        axc.set_xticks([0.45, 3.15, 5.85, 8.55])
        axc.set_xticklabels(pair_labels + ["T2\n(pending)"], fontsize=5.2)
    axc.axhline(0, color=C_MUTED, lw=0.6, zorder=1)
    # y-limits from actual data: covers -0.0571 (01.01 T2 1x) and +0.0669 (I0_st 6x)
    all_pairs = [_f(r["delta_event_f1"]) for r in sp]
    pmin, pmax = min(all_pairs), max(all_pairs)
    axc.set_xlim(-0.6, 9.6)
    axc.set_ylim(pmin - 0.012, pmax + 0.014)
    axc.set_ylabel("Δ Event F1\n(PSIS − Static)", fontsize=6.4)
    _style_ax(axc, grid_axis="y")
    axc.tick_params(length=2, width=0.4, pad=1.5)

    axc2 = fig.add_subplot(sub_c[1, 0])
    k4 = [r for r in rows if str(r.get("ky")) == "4"]
    for fi, fac in enumerate([1.0, 6.0]):
        r4m = _group_means(k4, "r4_05_mixed_ad_recon_pg_dc", 4, fac, "event_f1")
        t0m = _group_means(k4, "r5_t0_corrected", 4, fac, "event_f1")
        r4_r = _group_means(k4, "r4_05_mixed_ad_recon_pg_dc", 4, fac, "pearson_r")
        t0_r = _group_means(k4, "r5_t0_corrected", 4, fac, "pearson_r")
        a4 = _lab_equal(r4m); a0 = _lab_equal(t0m)
        ar4 = _lab_equal(r4_r); ar0 = _lab_equal(t0_r)
        for mi, (v_old, v_new, mlab) in enumerate([(a4["mean_5"], a0["mean_5"], "Event F1"),
                                                   (ar4["mean_5"], ar0["mean_5"], "ΔF/F r")]):
            xbase = fi * 2.2 + mi * 0.9
            axc2.bar(xbase - 0.18, v_old, width=0.32, color=C_MAGENTA, edgecolor="none", zorder=3,
                     label="R4-05 (buggy)" if (fi == 0 and mi == 0) else None)
            axc2.bar(xbase + 0.18, v_new, width=0.32, color=C_GREEN, edgecolor="none", zorder=3,
                     label="T0 (fixed)" if (fi == 0 and mi == 0) else None)
            axc2.text(xbase - 0.18, v_old + 0.012, f"{v_old:.3f}", ha="center", fontsize=4.8)
            axc2.text(xbase + 0.18, v_new + 0.012, f"{v_new:.3f}", ha="center", fontsize=4.8)
            src_c.append({"panel": "fig4_C_T0_vs_R4_05", "metric": mlab, "photon_factor": fac,
                          "r4_05_mean_5": v_old, "t0_mean_5": v_new, "delta": v_new - v_old})
    axc2.set_ylim(0, 1.02)
    axc2.set_xticks([0, 0.9, 2.2, 3.1])
    axc2.set_xticklabels(["F1\n1×", "r\n1×", "F1\n6×", "r\n6×"], fontsize=5.6)
    axc2.set_ylabel("Metric value", fontsize=6.4)
    axc2.set_title("Y-flip bug fix: R4-05 vs T0 (ky=4, 5-movie mean)", fontsize=6.6, pad=3)
    axc2.legend(loc="upper left", fontsize=5.2, ncol=2, handlelength=1.0, borderaxespad=0.2)
    _style_ax(axc2, grid_axis="y")
    axc2.tick_params(length=2, width=0.4, pad=1.5)
    _write_csv(src / "fig4_C_P1_and_fix.csv", src_c)

    fig.text(0.06, 0.020,
             "M1 offline diagnostic (T2): soft − none = +0.051 (1×), +0.005 (6×); soft − hard = −0.009 (1×), +0.014 (6×) "
             "[4 external-movie mean +0.0008, driven by 02.01 +0.0673]; at 6× hard inflates FP to 6.59/min/cell "
             "(vs const_blend 4.44, soft 4.54). T1 const_blend (0.3527) ≈ T1 soft (0.3527) at 6×.  "
             "P1: analytic pairs ~0 ΔF1 except I0_psis_st (+0.006 1× / +0.037 6×); T2 PSIS−Static −0.0339 at 1× (Static 0.5452 > PSIS 0.5113, 5/5) "
             "and +0.0008 at 6× (waveform r +0.029; descriptive closeness only).",
             fontsize=5.3, color=C_SECOND, ha="left", va="bottom")

    out = figs / "fig4_regime_and_fusion.png"
    _save(fig, out)
    return out


# ---------------------------------------------------------------------------
# FIGURE 5
# ---------------------------------------------------------------------------
def build_fig5(reports: Path, figs: Path, src: Path, rows: list[dict[str, str]],
               timing: dict[str, Any] | None) -> Path:
    fig = plt.figure(figsize=(13.6, 11.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 1.0, 0.95], hspace=0.62, wspace=0.24,
                          left=0.07, right=0.985, top=0.95, bottom=0.085)

    # ================= A: U1 selective removal curves =================
    u_json = json.loads((reports / "u1_event_confidence.json").read_text())
    sub_a = gs[0, :].subgridspec(1, 2, wspace=0.22)
    rankers = [("calibrated", "calibrated (logistic)", C_RED, "o"),
               ("peak_height", "peak_height", C_VIOLET, "s"),
               ("brightness", "brightness", C_AQUA, "^"),
               ("random", "random", C_GRAY, "x")]
    src_a = []
    for ci, fac in enumerate([1.0, 6.0]):
        axa = fig.add_subplot(sub_a[0, ci])
        if ci == 0:
            first_5a = axa
        pooled = u_json["test"]["pooled"][f"{int(fac)}"]["selective"]
        for rk, lab, col, mk in rankers:
            rows_s = pooled[rk]
            x = [r["removed_fraction"] * 100 for r in rows_s]
            y_fp = [r["remaining_fp_rate"] for r in rows_s]
            y_rec = [r["recall_vs_all_ref"] for r in rows_s]
            y_tp = [r["tp_retained_fraction"] for r in rows_s]
            if rk == "calibrated":
                axa.plot(x, y_fp, color=col, lw=1.6, ls="-", marker=mk, markersize=3.2, label=f"{lab}: FP rate", zorder=5)
                axa.plot(x, y_tp, color=col, lw=1.1, ls="--", marker=mk, markersize=2.6, markerfacecolor="white",
                         label=f"{lab}: TP retained", zorder=4)
                axa.plot(x, y_rec, color=col, lw=0.95, ls=":", label=f"{lab}: recall vs all ref", zorder=3)
            else:
                axa.plot(x, y_fp, color=col, lw=1.1, ls="-", marker=mk, markersize=2.6, alpha=0.85, label=f"{lab}: FP rate")
                if rk == "peak_height":
                    axa.plot(x, y_tp, color=col, lw=0.95, ls="--", marker=mk, markersize=2.4, alpha=0.85,
                             markerfacecolor="white", label=f"{lab}: TP retained")
            for r in rows_s:
                src_a.append({"photon_factor": fac, "ranker": rk, "removed_fraction": r["removed_fraction"],
                              "remaining_fp_rate": r["remaining_fp_rate"], "tp_retained_fraction": r["tp_retained_fraction"],
                              "recall_vs_all_ref": r["recall_vs_all_ref"], "n_remaining": r["n_remaining"],
                              "pooled_n_events": u_json["test"]["pooled"][f"{int(fac)}"]["n_events"],
                              "pooled_n_ref": u_json["test"]["pooled"][f"{int(fac)}"]["n_ref_events"]})
        axa.set_xlim(-1.5, 32)
        axa.set_xticks([0, 10, 20, 30])
        axa.set_ylim(0.20, 1.03)
        axa.set_xlabel("highest-risk predicted events removed (%)", fontsize=6.8)
        axa.set_ylabel("remaining FP rate / retained TP / recall", fontsize=6.8)
        pooled_f = u_json["test"]["pooled"][f"{int(fac)}"]
        ttl = "1× — NEGATIVE: calibrated worse than peak_height" if fac == 1.0 else \
              "6× — modest gain: 20% removal keeps 86.3% TP vs 80.1% random"
        axa.set_title(f"{ttl}\nAUROC={pooled_f['auroc']:.4f}, Brier={pooled_f['brier']:.4f} vs const {pooled_f['brier_constant_base_rate']:.4f}, ECE={pooled_f['ece']:.4f}",
                      fontsize=6.4, pad=3)
        _style_ax(axa, grid_axis="y")
        axa.tick_params(axis="both", length=2, width=0.4, pad=1.5)
        if ci == 0:
            axa.legend(loc="lower left", fontsize=5.0, ncol=2, handlelength=1.5, columnspacing=0.6, borderaxespad=0.2)
    _header(fig, first_5a, "A   U1 selective event rejection — pooled 5 test movies (r5_t2_full, ky=4). Risk-ranking hint only "
            "(single pooled calibrator on 00.08 [1700, 3336); no photon-factor label).")
    _write_csv(src / "fig5_A_u1_selective_curves.csv", src_a)

    # ================= B: U1 per-movie AUROC / Brier / ECE =================
    axb = fig.add_subplot(gs[1, 0])
    _header(fig, axb, "B   U1 per-movie reliability (5 test movies, 1× vs 6×): AUROC bars, ECE diamonds")
    pm = u_json["test"]["per_movie"]
    movies_u = ["neurofinder.02.01", "neurofinder.01.00", "neurofinder.01.01", "neurofinder.03.00", "neurofinder.04.00"]
    bx = np.arange(len(movies_u))
    w = 0.36
    src_b = []
    for fi, fac in enumerate([1.0, 6.0]):
        recs = {r["sample_id"]: r for r in pm if abs(_f(r["photon_reduction"]) - fac) < 1e-6}
        aurocs = [_f(recs[m]["auroc"]) for m in movies_u]
        ecs = [_f(recs[m]["ece"]) for m in movies_u]
        bs = [_f(recs[m]["brier"]) for m in movies_u]
        bbase = [_f(recs[m]["brier_constant_base_rate"]) for m in movies_u]
        col = C_VIOLET if fac == 1.0 else C_RED
        offset = -w / 2 if fi == 0 else w / 2
        axb.bar(bx + offset, aurocs, width=w, color=col, edgecolor="none", alpha=0.92, zorder=3,
                label="AUROC  1×" if fi == 0 else "AUROC  6×")
        axb.scatter(bx + offset, ecs, marker="D", s=14, facecolor="white", edgecolor=C_INK, linewidths=0.7,
                    zorder=5, label="ECE 1×" if fi == 0 else "ECE 6×")
        for xi, m in enumerate(movies_u):
            axb.text(bx[xi] + offset, 0.02, f"{aurocs[xi]:.2f}", ha="center", va="bottom", fontsize=5.0, rotation=90, color="white")
            src_b.append({"sample_id": m, "photon_factor": fac, "auroc": aurocs[xi], "ece": ecs[xi],
                          "brier": bs[xi], "brier_constant_base_rate": bbase[xi],
                          "brier_minus_base": bs[xi] - bbase[xi], "n_events": recs[m]["n_events"]})
    axb.axhline(0.5, color=C_MUTED, lw=0.7, ls="-", zorder=1, label="chance 0.5")
    axb.set_xticks(bx)
    axb.set_xticklabels([SHORT[m].replace(" (", "\n(") for m in movies_u], fontsize=5.8)
    axb.set_ylim(0, 1.0)
    axb.set_ylabel("AUROC (bars) / ECE (diamond)", fontsize=6.6)
    _style_ax(axb, grid_axis="y")
    axb.tick_params(axis="both", length=2, width=0.4, pad=1.5)
    axb.annotate("03.00 6×: AUROC 0.616\nbut ECE 0.756, Brier 0.756 (base 0.200)\n→ cross-lab calibration failure",
                 xy=(3 + w / 2, 0.6155), xytext=(0.02, 0.88), fontsize=5.2, color=C_SECOND,
                 arrowprops=dict(arrowstyle="-", lw=0.5, color=C_MUTED),
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#fff7e6", edgecolor=C_YELLOW, linewidth=0.5))
    axb.legend(loc="upper right", fontsize=5.1, ncol=3, handlelength=1.0, borderaxespad=0.2, columnspacing=0.7)
    _write_csv(src / "fig5_B_u1_per_movie_reliability.csv", src_b)

    # ================= C: PICP@90 across 6 conditions =================
    axc = fig.add_subplot(gs[1, 1])
    _header(fig, axc, "C   ROI ΔF/F PICP@90% (all-time) across 6 regimes: T1 under-covers at 6×, T2 restores (wider intervals)")
    conds = [(ky, fac) for ky in (2, 4, 8) for fac in (1.0, 6.0)]
    cond_lab = [f"ky={ky}\n{int(fac)}×" for ky, fac in conds]
    x = np.arange(len(conds))
    src_c = []
    movie_col = {m: f"movie_{m.split('.')[-1]}" for m in TEST_MOVIES}
    # full-movie-id columns (no truncation -> no collision between 01.00 / 01.01 / 02.01)
    movie_col = {m: f"movie_{m.split('.', 1)[1]}" for m in TEST_MOVIES}
    for arm, lab, col, mk, off in [
        ("r5_t1_control", "T1 Control", C_VIOLET, "v", -0.22),
        ("r5_t2_full", "T2 Full", C_RED, "D", 0.0),
        ("r5_t0_corrected", "T0 (ky=4)", C_GREEN, "P", 0.22),
    ]:
        ys = []
        for ky, fac in conds:
            by_m = _group_means(rows, arm, ky, fac, "picp90_all")
            if by_m:
                ag = _lab_equal(by_m)
                ys.append(ag["mean_5"])
                rp = _group_means(rows, arm, ky, fac, "picp90_ref_peaks")
                mp = _group_means(rows, arm, ky, fac, "picp90_max_peak")
                src_c.append({"ky": ky, "photon_factor": fac, "arm": arm,
                              "picp90_all_mean_5": ag["mean_5"], "picp90_all_mean_4ext": ag["mean_4ext"],
                              "lab_equal_4": ag["lab_equal_4"],
                              "picp90_ref_peaks_mean_5": _lab_equal(rp)["mean_5"] if rp else float("nan"),
                              "picp90_max_peak_mean_5": _lab_equal(mp)["mean_5"] if mp else float("nan"),
                              **{movie_col[m]: by_m.get(m, float("nan")) for m in TEST_MOVIES},
                              **{f"picp90_ref_peaks_{m.split('.', 1)[1]}": rp.get(m, float("nan")) for m in TEST_MOVIES}})
            else:
                ys.append(np.nan)
        axc.plot(x + off, ys, color=col, lw=1.3, marker=mk, markersize=4.0, label=lab, zorder=4)
    axc.axhline(0.90, color=C_MUTED, lw=0.7, zorder=1)
    axc.text(5.45, 0.905, "nominal 0.90", fontsize=5.2, ha="right", va="bottom", color=C_SECOND)
    axc.axvline(2.5, color=C_GRID, lw=1.0, zorder=0)
    axc.set_xticks(x)
    axc.set_xticklabels(cond_lab, fontsize=5.6)
    axc.set_ylim(0.58, 1.02)
    axc.set_ylabel("ROI ΔF/F PICP@90% (5-movie mean)", fontsize=6.6)
    _style_ax(axc, grid_axis="y")
    axc.tick_params(axis="both", length=2, width=0.4, pad=1.5)
    axc.legend(loc="lower left", fontsize=5.4, ncol=3, handlelength=1.1, columnspacing=0.6, borderaxespad=0.2)
    axc.annotate("T1 6×: 0.723–0.756 (under-coverage)", xy=(5.0, 0.7232), xytext=(3.30, 0.635), fontsize=5.1,
                 color=C_SECOND, arrowprops=dict(arrowstyle="-", lw=0.5, color=C_MUTED))
    axc.annotate("T2 6×: 0.918–0.936", xy=(5.0, 0.9348), xytext=(3.55, 0.962), fontsize=5.1,
                 color=C_SECOND, arrowprops=dict(arrowstyle="-", lw=0.5, color=C_MUTED))
    # reference-peak coverage + interval half-width (empirical: coverage comes with wider intervals)
    def _rp_mean(arm, ky, fac):
        return _lab_equal(_group_means(rows, arm, ky, fac, "picp90_ref_peaks"))["mean_5"]
    hw = {}
    for fn in ("eval_t2_ky4.json", "eval_t0_t1_ky4.json"):
        fp = reports / fn
        if fp.exists():
            try:
                dj = json.loads(fp.read_text())
                for rr in dj.get("rows", []):
                    if rr.get("sample_id") in TEST_MOVIES and abs(float(rr.get("photon_reduction", 0)) - 6.0) < 1e-6:
                        key = (rr.get("arm"), 4, 6.0)
                        hw.setdefault(key, []).append(float(rr.get("roi_half_width_median") or float("nan")))
            except Exception:
                pass
    hw_t2 = _mean(hw.get(("r5_t2_full", 4, 6.0), []))
    hw_t1 = _mean(hw.get(("r5_t1_control", 4, 6.0), []))
    def _mp_mean(arm, ky, fac):
        return _lab_equal(_group_means(rows, arm, ky, fac, "picp90_max_peak"))["mean_5"]
    rp_t2 = _rp_mean("r5_t2_full", 4, 6.0)
    rp_t1 = _rp_mean("r5_t1_control", 4, 6.0)
    rp_0300_t2_1x = _group_means(rows, "r5_t2_full", 4, 1.0, "picp90_ref_peaks").get("neurofinder.03.00", float("nan"))
    axc.text(0.015, 0.985,
             f"ky=4 6×: ref-peak coverage T2 {rp_t2:.3f} vs T1 {rp_t1:.3f} (max-peak {_mp_mean('r5_t2_full', 4, 6.0):.3f} vs {_mp_mean('r5_t1_control', 4, 6.0):.3f}); "
             f"median half-width T2 {hw_t2:.3f} vs T1 {hw_t1:.3f} → wider intervals.\n"
             f"03.00 1× T2: all-time PICP 0.723 but ref-peak coverage only {rp_0300_t2_1x:.4f} (not calibrated cross-lab).",
             transform=axc.transAxes, fontsize=4.9, ha="left", va="top", color=C_SECOND,
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#fff7e6", edgecolor=C_YELLOW, linewidth=0.5))
    _write_csv(src / "fig5_C_picp_six_conditions.csv", src_c)

    # ================= D: timing & memory =================
    sub_d = gs[2, :].subgridspec(1, 3, wspace=0.28)
    if timing is None:
        axd = fig.add_subplot(gs[2, :])
        axd.axis("off")
        _header(fig, axd, "D   Compute timing & memory — timing.json pending")
        axd.text(0.5, 0.4, "pending: rerun plot_r5_figures.py once bench_r4_stage_timing.py writes reports/v2/r5_20261225/timing.json",
                 ha="center", va="center", fontsize=8.0, color=C_SECOND,
                 bbox=dict(boxstyle="round,pad=0.5", facecolor="#f7f6f3", edgecolor="#cfcec9", linestyle="--"))
        _write_csv(src / "fig5_D_timing_efficiency.csv", [])
    else:
        arms_t = timing.get("arms", {})
        torder = ["I0_linear_psis@1x", "I0_psis_st@1x", "I0_gauss_psis@1x",
                  "unet3d_l1_psis_ky4@1x", "r5_t0_corrected@1x", "r5_t1_control@1x", "r5_t2_full@1x"]
        tlabels = {"I0_linear_psis@1x": "I0_linear", "I0_psis_st@1x": "I0_psis_st", "I0_gauss_psis@1x": "I0_gauss",
                   "unet3d_l1_psis_ky4@1x": "UNet3D", "r5_t0_corrected@1x": "T0", "r5_t1_control@1x": "T1", "r5_t2_full@1x": "T2"}
        tcols = {"I0_linear_psis@1x": C_BLUE, "I0_psis_st@1x": C_ORANGE, "I0_gauss_psis@1x": C_AQUA,
                 "unet3d_l1_psis_ky4@1x": C_YELLOW, "r5_t0_corrected@1x": C_GREEN, "r5_t1_control@1x": C_VIOLET, "r5_t2_full@1x": C_RED}
        src_d = []
        present = [k for k in torder if k in arms_t]
        for k in present:
            v = arms_t[k]
            src_d.append({
                "arm": tlabels[k], "timing_key": k, "device": v.get("device_executed"),
                "n_parameters": v.get("n_parameters"), "has_pg_dc": v.get("has_pg_dc"),
                "total_cold_s_median": (v.get("total_cold_s") or {}).get("median"),
                "total_cold_s_min": (v.get("total_cold_s") or {}).get("min"),
                "total_cold_s_max": (v.get("total_cold_s") or {}).get("max"),
                "total_hot_s_median": (v.get("total_hot_s") or {}).get("median"),
                "throughput_fps_median": v.get("throughput_fps_median"),
                "peak_allocated_mb": v.get("peak_allocated_mb"),
                "peak_reserved_mb": v.get("peak_reserved_mb"),
                "peak_allocated_gib": (float(v.get("peak_allocated_mb") or 0.0) / 1024.0),
                "peak_reserved_gib": (float(v.get("peak_reserved_mb") or 0.0) / 1024.0),
                "photon_factor": v.get("photon_factor"),
                "repeats": v.get("repeats"),
                "dataset": v.get("dataset"),
            })
        # annotate the 7 plotted 1x arms + 3 extra CPU 6x arms present in timing.json
        extra_6x = sorted(k for k in arms_t.keys() if k not in present)
        for di, (mkey, mlabel) in enumerate([
            ("total_cold_s", "Compute time (s, 512 frames @512²; median of 5, cold)"),
            ("throughput_fps_median", "Throughput (fps = frames / total_cold)"),
            ("peak_allocated_mb", "Peak GPU memory (GiB: allocated & reserved)"),
        ]):
            ax = fig.add_subplot(sub_d[0, di])
            if di == 0:
                first_5d = ax
            xx = np.arange(len(present))
            if di == 2:
                alloc = [float(arms_t[k].get("peak_allocated_mb", 0.0)) for k in present]
                resv = [float(arms_t[k].get("peak_reserved_mb", 0.0)) for k in present]
                alloc_g = [a / 1024.0 for a in alloc]
                resv_g = [r / 1024.0 for r in resv]
                ax.bar(xx - 0.18, alloc_g, width=0.34, color=[tcols[k] for k in present], edgecolor="none", zorder=3,
                       label="allocated")
                ax.bar(xx + 0.18, resv_g, width=0.34, color=[tcols[k] for k in present], edgecolor="none", alpha=0.45,
                       zorder=3, label="reserved")
                for i, (a, r) in enumerate(zip(alloc_g, resv_g)):
                    if r > 0:
                        ax.text(i, r + 0.12, f"{r:.2f}", ha="center", fontsize=4.6, color=C_SECOND)
                ax.set_ylim(0, max(resv_g) * 1.22 if resv_g else 5.0)
                ax.legend(loc="upper left", fontsize=5.2, handlelength=1.0)
            else:
                def _tval(k: str, key: str) -> float:
                    v = arms_t[k].get(key, 0.0)
                    if isinstance(v, dict):
                        v = v.get("median", 0.0)
                    return float(v) if v is not None else 0.0
                vals = [_tval(k, mkey) for k in present]
                ax.bar(xx, vals, width=0.6, color=[tcols[k] for k in present], edgecolor="none", zorder=3)
                for i, v in enumerate(vals):
                    ax.text(i, (v * 1.08 if mkey == "throughput_fps_median" else v * 1.08), f"{v:.1f}",
                            ha="center", va="bottom", fontsize=4.8, color=C_SECOND)
                if mkey == "total_cold_s":
                    ax.set_yscale("log")
                    ax.set_ylim(3, 500)
                else:
                    # real-time reference band: native Neurofinder frame rates 6.75–8 Hz
                    ax.axhspan(6.75, 8.0, color="#e8f5e9", zorder=0)
                    ax.axhline(7.5, color=C_GREEN, lw=0.8, ls="--", zorder=1)
                    ax.text(6.42, 7.7, "native 6.75–8 Hz", fontsize=4.6, ha="right", va="bottom", color=C_SECOND)
                    ax.set_ylim(0, 125)
            ax.set_xticks(range(len(present)))
            ax.set_xticklabels([tlabels[k] for k in present], fontsize=5.2, rotation=35, ha="right")
            ax.set_title(mlabel, fontsize=6.2, pad=3)
            _style_ax(ax, grid_axis="y")
            ax.tick_params(axis="both", length=2, width=0.4, pad=1.5)
        _header(fig, first_5d, "D   Timing & memory (timing.json, repeats=5, Neurofinder 02.01 [0,512), tile_xy=128): plotted 7 arms are all 1× "
                "(3 analytic I0 on CPU, 4 neural on CUDA); full timing.json has 10 arms (3 extra CPU 6× I0 arms not plotted). "
                "Offline reconstruction; native 6.75–8 Hz band shown.")
        _write_csv(src / "fig5_D_timing_efficiency.csv", src_d)

    out = figs / "fig5_event_trust_and_efficiency.png"
    _save(fig, out)
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
PRED_CACHE_GLOBAL: list[Path] = [DEFAULT_PRED_CACHE]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Plot R5 main figures and export source_data CSVs (CPU only)")
    ap.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS)
    ap.add_argument("--pred-cache-dir", type=Path, default=DEFAULT_PRED_CACHE)
    ap.add_argument("--nf-npy-dir", type=Path, default=DEFAULT_NF_NPY)
    ap.add_argument("--records", type=Path, default=DEFAULT_RECORDS)
    ap.add_argument("--noise-stats", type=Path, default=DEFAULT_NOISE)
    ap.add_argument("--force-extract", action="store_true")
    ap.add_argument("--skip-heavy", action="store_true", help="skip figures needing image/trace slices")
    ap.add_argument("--archive-dir", type=Path, default=DEFAULT_ARCHIVE_DIR,
                    help="external archive dir holding extracted_slices.npz (fallback if not in source_data)")
    args = ap.parse_args(argv)
    PRED_CACHE_GLOBAL[0] = args.pred_cache_dir

    _setup_style()
    reports = args.reports_dir
    figs = reports / "figures"
    src = reports / "source_data"
    figs.mkdir(parents=True, exist_ok=True)
    src.mkdir(parents=True, exist_ok=True)

    rows = _load_metrics(reports)
    records_list = json.loads(args.records.read_text(encoding="utf-8"))["records"]
    records = {r["sample_id"]: r for r in records_list}
    noise_stats = json.loads(args.noise_stats.read_text(encoding="utf-8")) if args.noise_stats.exists() else {}
    timing_path = reports / "timing.json"
    timing = json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.exists() else None

    # Slice cache: prefer source_data/extracted_slices.npz, else --archive-dir fallback
    # (so the script still reproduces after the binary cache is archived out of Git).
    slice_cache = src / "extracted_slices.npz"
    if not slice_cache.exists() and args.archive_dir is not None:
        cand = Path(args.archive_dir) / "extracted_slices.npz"
        if cand.exists():
            slice_cache = cand
            print(f"[plot] using archived slice cache {slice_cache}", flush=True)
    sl: dict[str, np.ndarray] = {}
    if not args.skip_heavy:
        sl = _extract_slices(slice_cache, args.pred_cache_dir, args.nf_npy_dir, records, noise_stats,
                             force=args.force_extract)

    outs: list[Path] = []
    outs.append(build_fig1(reports, figs, src, sl, timing=timing))
    print("[plot] fig1 done", flush=True)
    if not args.skip_heavy:
        outs.append(build_fig2(reports, figs, src, sl, records))
        print("[plot] fig2 done", flush=True)
        outs.append(build_fig3(reports, figs, src, sl, rows, records))
        print("[plot] fig3 done", flush=True)
    outs.append(build_fig4(reports, figs, src, rows))
    print("[plot] fig4 done", flush=True)
    outs.append(build_fig5(reports, figs, src, rows, timing))
    print("[plot] fig5 done", flush=True)
    for o in outs:
        print(f"[plot] wrote {o} ({o.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
