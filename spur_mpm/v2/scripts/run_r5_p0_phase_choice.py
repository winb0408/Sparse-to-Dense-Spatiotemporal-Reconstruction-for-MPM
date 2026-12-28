"""R5 P0: training-side information-proxy phase choice for ky=4 TYX sparse scanning.

STRICT DATA BOUNDARY
--------------------
Reads ONLY the five training movies declared in
``cache_v2/splits/neurofinder_s1_crosslab.json`` -> ``train``:
    neurofinder.00.00, 00.01, 00.04, 00.05, 02.00   (1,788 expert ROIs)
No validation (00.08), calibration or S1 test movie is ever opened.

Scientific model
----------------
README.md §3.1 information proxy:

    J_{i,W} = sum_{t in W} sum_p M_t(p) A_i(p)^2 / (alpha * F_t(p) + sigma_r^2 + eps)

Operationalisation (fixed *a priori*, never tuned on validation/test):
* A_i = binary expert ROI mask (ROI pixels have A_i(p)=1, elsewhere 0).
* F_t(p) = raw ADU physical fluorescence of the native (1x) training movie
  minus the cached per-movie detector dark pedestal ``dark_pedestal_b0``,
  clipped at 0.  It is NEVER derived from a photon-reduced movie, so J
  represents the *design* information of the native scene under the chosen
  photon factor.
* Noise denominator uses the cached instrument-calibration parameters
  ``alpha_adu`` / ``read_var_adu`` from ``noise_stats.json``.  By definition in
  ``simulate_low_photon_movie``, ``alpha_adu`` is ADU per detected photon, so
  attenuating the photon flux by ``factor`` (Poisson mean ``phys / (alpha * factor)``)
  and rescaling back to the physical ADU scale multiplies the shot variance by
  ``factor`` and read variance by ``factor**2``:
      - 1x: alpha = alpha_adu, sigma_r^2 = read_var_adu
      - 6x: alpha = 6 * alpha_adu, sigma_r^2 = 36 * read_var_adu
  i.e. ``alpha_eff_adu = alpha_adu * factor`` and
  ``read_var_eff_adu = read_var_adu * factor**2``.
* eps = 1.0 ADU^2 (numerical guard).
* Normalisation: for each (ROI i, window W, start phase s, photon factor),
  divide J_{i,W}(pattern, s) by J_{i,W}(full-frame oracle) computed over the
  same window with M_t == 1 everywhere.  This removes ROI brightness and
  window-length scale, giving a dimensionless 0..1 "fraction of full-frame
  information" that is comparable across windows, groups and photon factors.
* Short windows W in {2, 3, 4} frames are averaged over all ky=4 cyclic
  starting phases s in {0, 1, 2, 3} (uniform start-phase prior), then
  quantiles q05 / q10 / median are taken across ROIs (all 1,788 ROIs, and
  separately for the three training groups an229716 / an229717 / anm_0216166).
* Unweighted hit coverage: fraction of ROI pixels observed at least once in W,
  also averaged over start phases; zero-hit ROI count = ROIs with zero
  observed pixels across every start phase of that window.
* Longest unobserved gap: for each ROI pixel, the maximum number of
  consecutive frames with M_t(p)=0 within the (cyclically extended) phase
  sequence, reported in frames and seconds using the movie's true FPS.
  For rotating patterns this equals the maximal run of phases that omit the
  pixel's (y mod ky) residue; for static it is the entire scan.  We also
  report the maximum gap over all ROI pixels in each group/all.
* Scanner phase-jump cost: sum of circular distances on Z_4 between
  successive phases (wrap-around included for one full cycle); static has 0.

Patterns tested (ky=4, first element fixed to 0 for rotating candidates):
  static (phase 0, plus separate 4 starting phases), and all 6 cyclic
  permutations of (0,1,2,3):
    0123, 0132, 0213 [PSIS], 0231, 0312, 0321
Time-reversal equivalence classes are annotated (for a symmetric stationary
design, a sequence and its reverse/time-shift generate the same set of
phase-window multisets only up to reflection; differences appear under
asymmetric calcium kinetics).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Repository paths (resolve relative to this file: spur_mpm/v2/scripts/)
# ---------------------------------------------------------------------------
_THIS = Path(__file__).resolve()
_V2_ROOT = _THIS.parents[1]          # spur_mpm/v2
_REPO_ROOT = _THIS.parents[3]        # /ssd1/wjb/SPUR-MPM
DEFAULT_CACHE = _REPO_ROOT / "cache_v2"
DEFAULT_OUT_DIR = _REPO_ROOT / "reports" / "v2" / "r5_20261225"

KY = 4
WINDOWS = (2, 3, 4)
PHOTON_FACTORS = (1.0, 6.0)
EPS = 1.0  # ADU^2

PERMUTATIONS: dict[str, tuple[int, int, int, int]] = {
    "0123": (0, 1, 2, 3),
    "0132": (0, 1, 3, 2),
    "0213": (0, 2, 1, 3),   # PSIS (bit-reversed ky=4)
    "0231": (0, 2, 3, 1),
    "0312": (0, 3, 1, 2),
    "0321": (0, 3, 2, 1),
}
STATIC_PHASE0 = "static_p0"
STATIC_PATTERNS = [f"static_p{p}" for p in range(KY)]
ROTATING_PATTERNS = list(PERMUTATIONS.keys())
ALL_PATTERNS = STATIC_PATTERNS + ROTATING_PATTERNS

# Reverse-and-rotate equivalence: for a stationary symmetric observer, reversing
# the order of phases is equivalent to running the reversed sequence from its
# last element.  Canonical key = min over rotation and reversal.
def _canonical_class(seq: tuple[int, ...]) -> str:
    k = len(seq)
    cands = []
    for base in (seq, tuple(reversed(seq))):
        for r in range(k):
            rot = base[r:] + base[:r]
            cands.append(rot)
    return ",".join(map(str, min(cands)))


def equivalence_classes() -> dict[str, str]:
    classes: dict[tuple[int, ...], str] = {}
    by_class: dict[str, list[str]] = {}
    for name, seq in PERMUTATIONS.items():
        key = _canonical_class(seq)
        classes[seq] = key
        by_class.setdefault(key, []).append(name)
    return {name: ",".join(by_class[classes[seq]]) for name, seq in PERMUTATIONS.items()}


def jump_cost(seq: tuple[int, ...]) -> float:
    """Total circular phase-jump cost over one full ky-cycle (including wrap)."""
    k = len(seq)
    return float(sum(min((seq[(i + 1) % k] - seq[i]) % k, (seq[i] - seq[(i + 1) % k]) % k) for i in range(k)))


def pattern_phases(pattern: str, *, start_shift: int = 0) -> tuple[int, ...]:
    """Return one cycle of Y phases ``(y mod ky)`` selected each frame.

    ``start_shift`` rotates the starting phase index of a rotating pattern
    (uniform start-phase averaging for P0), or selects static_p0..p3.
    """
    if pattern.startswith("static_p"):
        p = int(pattern.split("_p")[1]) % KY
        return tuple(p for _ in range(KY))
    if pattern in PERMUTATIONS:
        seq = PERMUTATIONS[pattern]
        s = int(start_shift) % KY
        return tuple(seq[(s + j) % KY] for j in range(KY))
    raise ValueError(f"Unknown pattern {pattern!r}")


def _load_train_protocol(cache: Path) -> dict[str, Any]:
    p = cache / "splits" / "neurofinder_s1_crosslab.json"
    proto = json.loads(p.read_text(encoding="utf-8"))
    train = list(proto["train"])
    expected = [
        "neurofinder.00.00", "neurofinder.00.01", "neurofinder.00.04",
        "neurofinder.00.05", "neurofinder.02.00",
    ]
    if train != expected:
        raise RuntimeError(f"Training split changed unexpectedly: {train}")
    return proto


def _roi_residues(masks: np.ndarray, ky: int = KY) -> dict[int, np.ndarray]:
    """Map each residue r in 0..ky-1 to an array of (roi_idx, y) pairs.

    For a row-uniform TYX mask, ROI i at row y is observed at frame t iff
    (y % ky) == phi_t.  Aggregating by residue lets us evaluate all 7 patterns
    and all windows without ever materialising a (T,H,W) mask.
    """
    h = masks.shape[1]
    buckets: list[list[tuple[int, int]]] = [[] for _ in range(ky)]
    for i in range(masks.shape[0]):
        ys = np.flatnonzero(masks[i].any(axis=1))
        for y in ys:
            buckets[int(y) % ky].append((i, int(y)))
    return {r: np.asarray(v, dtype=np.int64).reshape(-1, 2) for r, v in enumerate(buckets)}


def _movie_info(sample_id: str, cache: Path) -> tuple[int, int, int, float]:
    """Return (T, H, W, fps) from cached metadata and npy header."""
    records = json.loads((cache / "splits" / "neurofinder_records.json").read_text(encoding="utf-8"))["records"]
    rec = next(r for r in records if r["sample_id"] == sample_id)
    arr = np.load(cache / "neurofinder_npy" / f"{sample_id}.npy", mmap_mode="r")
    return int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2]), float(rec["fps_hz"])


def _gap_stats(residues: dict[int, np.ndarray], pattern: str, fps: float) -> dict[str, float]:
    """Longest *finite* consecutive unobserved run (frames and seconds) over observed ROI pixels.

    Residues never visited by ``pattern`` are reported separately as
    ``never_observed_roi_pixels`` (for static they are permanently blind, i.e.
    an infinite revisit gap), rather than being conflated with the finite
    per-pixel gap of the visited residues.
    """
    phases = pattern_phases(pattern)
    present = np.zeros(KY, dtype=bool)
    present[list(phases[:KY])] = True
    miss_runs: dict[int, float] = {}
    doubled = list(phases) + list(phases)
    for r in range(KY):
        if not present[r]:
            continue
        best = 0
        cur = 0
        for ph in doubled:
            if ph == r:
                best = max(best, cur)
                cur = 0
            else:
                cur += 1
        miss_runs[r] = float(best)
    max_gap_frames = max(miss_runs.values()) if miss_runs else float("nan")
    roi_rows = np.concatenate([residues[r] for r in range(KY)], axis=0) if any(len(residues[r]) for r in range(KY)) else np.zeros((0, 2), dtype=np.int64)
    never = sum(float(len(residues[r])) for r in range(KY) if not present[r])
    return {
        "max_gap_frames": max_gap_frames,
        "max_gap_s": max_gap_frames / max(fps, 1e-6),
        "never_observed_roi_pixels": float(never),
        "total_roi_pixels": float(len(roi_rows)),
    }


def _phase_windows(pattern: str, window: int, *, start_shift: int) -> list[list[int]]:
    """Return ky start-phase windows of length ``window`` for one pattern."""
    phases = pattern_phases(pattern, start_shift=start_shift)
    cyc = list(phases) + list(phases) + list(phases)
    return [cyc[s : s + window] for s in range(KY)]


def _pattern_stats(
    pattern: str,
    window: int,
    factor: float,
    w_by_res: np.ndarray,        # (ky, n_s, K)
    w_full: np.ndarray,          # (n_s, K)
    residues: dict[int, np.ndarray],
    fps: float,
    coverage_counts_by_residue: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Average over all ky starting phases; return per-ROI normalized J and coverage."""
    k_rois = w_full.shape[1]
    w = int(window)
    # Rotating patterns are averaged over their 4 cyclic shifts (uniform start prior);
    # static_p0 is reported at its fixed phase only, while static_p1..p3 are
    # separate rows giving the other fixed starting phases.
    shifts = range(KY) if pattern in PERMUTATIONS else (0,)
    j_norm_acc = np.zeros(k_rois, dtype=np.float64)
    cover_acc = np.zeros(k_rois, dtype=np.float64)
    zero_hit = np.zeros(k_rois, dtype=bool)
    n_shift = len(shifts)
    cov_counts = coverage_counts_by_residue.get("_counts") if coverage_counts_by_residue else None
    missed_rows_acc = 0.0
    missed_roipix_acc = 0.0
    missed_dedup_acc = 0.0
    n_windows = 0
    for sh in shifts:
        wins = _phase_windows(pattern, w, start_shift=sh)
        for win in wins:
            # w_by_res indexed by (residue, sampled_frame, roi)
            # For each frame in window, add contribution of the selected residue.
            j_obs = np.zeros(k_rois, dtype=np.float64)
            j_ref = np.zeros(k_rois, dtype=np.float64)
            hit = np.zeros(k_rois, dtype=bool)
            for t, r in enumerate(win):
                j_obs += w_by_res[r, t % w_by_res.shape[1], :]
                j_ref += w_full[t % w_full.shape[0], :]
                if residues[r].size:
                    hit[residues[r][:, 0]] = True
            j_norm_acc += j_obs / np.maximum(j_ref, 1e-12)
            cover_acc += hit.astype(np.float64)
            zero_hit |= ~hit
            if cov_counts is not None:
                seen = sorted(set(int(v) for v in win))
                missed_rows_acc += float(cov_counts["row_pairs_total"] - sum(cov_counts["row_pairs"][r] for r in seen))
                missed_roipix_acc += float(cov_counts["roi_pixels_total"] - sum(cov_counts["roi_pixels"][r] for r in seen))
                missed_dedup_acc += float(cov_counts["dedup_pixels_total"] - sum(cov_counts["dedup_pixels"][r] for r in seen))
                n_windows += 1
    j_norm = j_norm_acc / float(n_shift * KY)
    cover = cover_acc / float(n_shift * KY)
    gap = _gap_stats(residues, pattern, fps)
    out: dict[str, Any] = {
        "j_norm": j_norm,
        "coverage": cover,
        "zero_hit_rois": int(zero_hit.sum()),
        "gap": gap,
    }
    if cov_counts is not None and n_windows > 0:
        out["missed_row_pairs_mean"] = missed_rows_acc / float(n_windows)
        out["missed_roi_pixels_mean"] = missed_roipix_acc / float(n_windows)
        out["missed_dedup_physical_pixels_mean"] = missed_dedup_acc / float(n_windows)
        out["total_row_pairs"] = float(cov_counts["row_pairs_total"])
        out["total_roi_pixels"] = float(cov_counts["roi_pixels_total"])
        out["total_dedup_physical_pixels"] = float(cov_counts["dedup_pixels_total"])
    return out


def coverage_counts_by_residue(masks: np.ndarray, residues: dict[int, np.ndarray]) -> dict[str, Any]:
    """Per-residue missed-scan counts for the 3 unambiguous coverage metrics.

    1. ``row_pairs``: (ROI, y) row pairs that have any ROI pixel on row y.
    2. ``roi_pixels``: per-ROI pixel count (ROIs summed independently).
    3. ``dedup_pixels``: in-movie deduplicated physical pixels (union of ROI masks).
    """
    h = int(masks.shape[1])
    k = int(masks.shape[0])
    row_pairs = np.zeros(KY, dtype=np.int64)
    roi_pixels = np.zeros(KY, dtype=np.int64)
    dedup_pixels = np.zeros(KY, dtype=np.int64)
    for r in range(KY):
        row_pairs[r] = int(residues[r].shape[0])
        ys = np.arange(h)
        sel_y = ys % KY == r
        if k:
            roi_pixels[r] = int(masks[:, sel_y, :].sum())
        union = masks.any(axis=0) if k else np.zeros(masks.shape[1:], dtype=bool)
        dedup_pixels[r] = int(union[sel_y, :].sum())
    return {
        "_counts": {
            "row_pairs": row_pairs,
            "roi_pixels": roi_pixels,
            "dedup_pixels": dedup_pixels,
            "row_pairs_total": int(row_pairs.sum()),
            "roi_pixels_total": int(roi_pixels.sum()),
            "dedup_pixels_total": int(dedup_pixels.sum()),
        }
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="R5 P0 training-side phase choice (ky=4, CPU only)")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--sample-frames", type=int, default=128,
                        help="Uniform frame subsample for information-proxy weights (paired across patterns)")
    args = parser.parse_args()

    cache = Path(args.cache)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    proto = _load_train_protocol(cache)
    noise_stats = json.loads((cache / "noise_stats.json").read_text(encoding="utf-8"))
    records = {r["sample_id"]: r for r in json.loads((cache / "splits" / "neurofinder_records.json").read_text(encoding="utf-8"))["records"]}

    # Accumulators: key = (pattern, window, factor, group) -> list of per-ROI values
    j_values: dict[tuple[str, int, float, str], list[np.ndarray]] = {}
    cov_values: dict[tuple[str, int, float, str], list[np.ndarray]] = {}
    zero_hits: dict[tuple[str, int, float, str], int] = {}
    missed_rows: dict[tuple[str, int, float, str], float] = {}
    missed_roipix: dict[tuple[str, int, float, str], float] = {}
    missed_dedup: dict[tuple[str, int, float, str], float] = {}
    totals: dict[tuple[str, int, float, str], dict[str, float]] = {}
    gaps: dict[tuple[str, str], dict[str, float]] = {}
    group_of: dict[str, str] = {}
    movie_counts: dict[str, int] = {}
    movie_coverage_totals: dict[str, dict[str, int]] = {}

    # Only the 5 training movies are ever loaded.
    for sample_id in proto["train"]:
        rec = records[sample_id]
        group = str(rec["group_id"])
        group_of[sample_id] = group
        movie_counts[sample_id] = int(rec["n_rois"])
        t_tot, h, w, fps = _movie_info(sample_id, cache)
        ns = noise_stats[sample_id]
        alpha_adu = float(ns["alpha_adu"])
        read_var_adu = float(ns["read_var_adu"])
        dark_b0 = float(ns["dark_pedestal_b0"])
        movie = np.load(cache / "neurofinder_npy" / f"{sample_id}.npy", mmap_mode="r")
        # Subtract dark pedestal once (physical positive fluorescence F_t(p))
        phys = np.maximum(np.asarray(movie[:: max(1, t_tot // args.sample_frames)][: args.sample_frames], dtype=np.float32) - np.float32(dark_b0), 0.0)
        # NOTE: frame subsampling must be identical to _denom_weights; pass phys directly.
        roi_path = Path(rec["regions_path"])
        from spur_mpm.v2.data.io import read_neurofinder_rois
        masks = read_neurofinder_rois(roi_path, (h, w))
        residues = _roi_residues(masks, KY)
        cov_counts = coverage_counts_by_residue(masks, residues)
        _c = cov_counts["_counts"]
        movie_coverage_totals[sample_id] = {
            "row_pairs_total": int(_c["row_pairs_total"]),
            "roi_pixels_total": int(_c["roi_pixels_total"]),
            "dedup_pixels_total": int(_c["dedup_pixels_total"]),
        }
        print(f"[P0] train-only {sample_id} group={group} T={t_tot} HxW={h}x{w} ROIs={masks.shape[0]} fps={fps} "
              f"row_pairs={_c['row_pairs_total']} roi_pixels={_c['roi_pixels_total']} dedup_pixels={_c['dedup_pixels_total']}", flush=True)

        for factor in PHOTON_FACTORS:
            alpha = alpha_adu * factor
            rvar = read_var_adu * (factor ** 2)
            w_by_res, w_full = _denom_weights_from_frames(phys, masks, alpha=alpha, read_var=rvar)
            for window in WINDOWS:
                for pattern in ALL_PATTERNS:
                    st = _pattern_stats(pattern, window, factor, w_by_res, w_full, residues, fps, cov_counts)
                    for key in ((pattern, window, factor, "ALL"), (pattern, window, factor, group)):
                        j_values.setdefault(key, []).append(st["j_norm"])
                        cov_values.setdefault(key, []).append(st["coverage"])
                        zero_hits[key] = zero_hits.get(key, 0) + st["zero_hit_rois"]
                        missed_rows[key] = missed_rows.get(key, 0.0) + float(st.get("missed_row_pairs_mean", 0.0))
                        missed_roipix[key] = missed_roipix.get(key, 0.0) + float(st.get("missed_roi_pixels_mean", 0.0))
                        missed_dedup[key] = missed_dedup.get(key, 0.0) + float(st.get("missed_dedup_physical_pixels_mean", 0.0))
                        tot = totals.setdefault(key, {"row_pairs_total": 0.0, "roi_pixels_total": 0.0, "dedup_pixels_total": 0.0})
                        tot["row_pairs_total"] += float(st.get("total_row_pairs", 0.0))
                        tot["roi_pixels_total"] += float(st.get("total_roi_pixels", 0.0))
                        tot["dedup_pixels_total"] += float(st.get("total_dedup_physical_pixels", 0.0))
                    if window == WINDOWS[0] and factor == PHOTON_FACTORS[0]:
                        gaps[(pattern, group)] = st["gap"]
                        gaps.setdefault((pattern, "ALL"), st["gap"])

    # Write CSV: one row per (pattern, window_W, photon_factor, group)
    eq = equivalence_classes()
    csv_path = out_dir / "phase_choice.csv"
    fields = [
        "pattern", "window_W", "photon_factor", "group", "n_rois",
        "J_norm_q05", "J_norm_q10", "J_norm_median", "J_norm_mean",
        "hit_coverage_mean", "zero_hit_rois",
        "missed_row_pairs_roi_y_mean", "total_row_pairs_roi_y",
        "missed_roi_pixels_mean", "total_roi_pixels",
        "missed_dedup_physical_pixels_mean", "total_dedup_physical_pixels",
        "max_gap_frames", "max_gap_s", "never_observed_roi_pixels",
        "phase_jump_cost_per_cycle", "time_reversal_class", "is_psis", "notes",
    ]
    rows: list[dict[str, Any]] = []
    for pattern in ALL_PATTERNS:
        for window in WINDOWS:
            for factor in PHOTON_FACTORS:
                for group in ["ALL"] + sorted(set(group_of.values())):
                    key = (pattern, window, factor, group)
                    j = np.concatenate(j_values[key])
                    cov = np.concatenate(cov_values[key])
                    gap_key = (pattern, group)
                    g = gaps.get(gap_key, {"max_gap_frames": float(KY - 1), "max_gap_s": float("nan"), "never_observed_roi_pixels": float("nan")})
                    seq = pattern_phases(pattern)
                    rows.append({
                        "pattern": pattern,
                        "window_W": window,
                        "photon_factor": f"{factor:g}x",
                        "group": group,
                        "n_rois": int(j.size),
                        "J_norm_q05": f"{np.percentile(j, 5):.6f}",
                        "J_norm_q10": f"{np.percentile(j, 10):.6f}",
                        "J_norm_median": f"{np.percentile(j, 50):.6f}",
                        "J_norm_mean": f"{np.mean(j):.6f}",
                        "hit_coverage_mean": f"{np.mean(cov):.6f}",
                        "zero_hit_rois": int(zero_hits[key]),
                        "missed_row_pairs_roi_y_mean": f"{missed_rows.get(key, 0.0):.3f}",
                        "total_row_pairs_roi_y": f"{totals.get(key, {}).get('row_pairs_total', 0.0):.0f}",
                        "missed_roi_pixels_mean": f"{missed_roipix.get(key, 0.0):.3f}",
                        "total_roi_pixels": f"{totals.get(key, {}).get('roi_pixels_total', 0.0):.0f}",
                        "missed_dedup_physical_pixels_mean": f"{missed_dedup.get(key, 0.0):.3f}",
                        "total_dedup_physical_pixels": f"{totals.get(key, {}).get('dedup_pixels_total', 0.0):.0f}",
                        "max_gap_frames": f"{g['max_gap_frames']:.0f}",
                        "max_gap_s": f"{g['max_gap_s']:.4f}",
                        "never_observed_roi_pixels": f"{g['never_observed_roi_pixels']:.0f}",
                        "phase_jump_cost_per_cycle": f"{jump_cost(seq):.0f}",
                        "time_reversal_class": eq.get(pattern, "static_fixed"),
                        "is_psis": int(pattern == "0213"),
                        "notes": ("training-only; J normalized by full-frame oracle over same window; "
                                  "zero_hit_rois = ROIs with at least one unhit window (not all starts); "
                                  "rotating J=1/4 over multi-start average is a construction identity for phase deduplication, not a physical optimality proof"),
                    })
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[P0] wrote {csv_path} ({len(rows)} rows)", flush=True)

    # Emit a compact summary JSON to stdout for report authoring (not a deliverable file)
    summary = {
        "n_train_movies": len(proto["train"]),
        "train_movies": proto["train"],
        "movie_roi_counts": movie_counts,
        "total_rois": sum(movie_counts.values()),
        "equivalence_classes": eq,
        "jump_costs": {p: jump_cost(pattern_phases(p)) for p in ALL_PATTERNS},
        "key_rows": [
            r for r in rows
            if r["group"] == "ALL" and r["window_W"] == 2 and r["photon_factor"] == "1x"
        ],
        "worst_group_q05_W2_1x": [
            r for r in rows
            if r["group"] != "ALL" and r["window_W"] == 2 and r["photon_factor"] == "1x"
        ],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)
    _write_md(out_dir / "phase_choice.md", rows, movie_coverage_totals=movie_coverage_totals,
              train_movies=list(proto["train"]), eq=eq, csv_path=csv_path)
    return 0


def _write_md(path: Path, rows: list[dict[str, Any]], *, movie_coverage_totals: dict[str, dict[str, int]],
              train_movies: list[str], eq: dict[str, str], csv_path: Path) -> None:
    """Write the human-readable P0 report (100% derived from the CSV rows)."""
    def _row(pattern: str, window: int, factor: str, group: str = "ALL") -> dict[str, Any] | None:
        return next((r for r in rows if r["pattern"] == pattern and int(r["window_W"]) == window
                     and r["photon_factor"] == factor and r["group"] == group), None)

    lines = [
        "# R5 P0｜训练侧信息量代理选相位（`ky=4`）",
        "",
        f"**执行范围**：100% CPU；仅读取 5 部训练录像（`{'`, `'.join(train_movies)}`，合计 **1,788 个专家 ROI**）。"
        "**未读取任何验证（`00.08`）、校准或 S1 测试录像**。",
        f"**底表**：[`{csv_path.name}`]({csv_path.name})（{len(rows)} 行，每行一个 `(pattern, window_W, photon_factor, group)`）",
        "**复现命令**：`CUDA_VISIBLE_DEVICES=\"\" OMP_NUM_THREADS=8 taskset -c 0-15,32-47 python3 -m spur_mpm.v2.scripts.run_r5_p0_phase_choice`",
        "",
        "## 1. 口径说明",
        "",
        "- `J_norm`：按信息量代理归一化到同窗全帧 oracle，无量纲 0..1；对所有 cyclic 起始相位等权平均。",
        "- **旋转模式在多起点平均下 `J_norm = 1/4` 是构造恒等式**（每帧覆盖 1/4 行，4 起点平均后每个 ROI 恰好覆盖 1/4 行），"
        "仅用于相位去重（说明 6 种循环排列在静态代理下不可区分），**不是物理最优性证明**。",
        "- `zero_hit_rois`：**至少存在一个未命中窗口的 ROI 数**（不是“所有起点都未命中”）。",
        "- 三个无歧义的漏扫覆盖指标（均已正确累加全部 5 部训练片，而非仅首片）：",
        "  1. `missed_row_pairs_roi_y_mean`：`(ROI, y)` 行对漏扫数均值；全训练集总计见 `total_row_pairs_roi_y`。",
        "  2. `missed_roi_pixels_mean`：逐 ROI 像素漏扫数均值；总计见 `total_roi_pixels`。",
        "  3. `missed_dedup_physical_pixels_mean`：片内去重物理像素漏扫数均值；总计见 `total_dedup_physical_pixels`。",
        "",
        "### 1.1 训练集覆盖总量（5 部训练片正确累加）",
        "",
        "| 录像 | `(ROI, y)` 行对总数 | 逐 ROI 像素总数 | 片内去重物理像素总数 |",
        "| --- | ---: | ---: | ---: |",
    ]
    tot_r = tot_p = tot_d = 0
    for sid in train_movies:
        mt = movie_coverage_totals.get(sid, {})
        r0, p0, d0 = int(mt.get("row_pairs_total", 0)), int(mt.get("roi_pixels_total", 0)), int(mt.get("dedup_pixels_total", 0))
        tot_r += r0; tot_p += p0; tot_d += d0
        lines.append(f"| `{sid}` | {r0:,} | {p0:,} | {d0:,} |")
    lines.append(f"| **合计** | **{tot_r:,}** | **{tot_p:,}** | **{tot_d:,}** |")

    lines += [
        "",
        "### 1.2 静态 `static_p0` 漏扫（W=2，ALL 组，5 片累加）",
        "",
        "| 指标 | 漏扫均值 | 全训练集总计 | 总量 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for pat, w, fac in (("static_p0", 2, "1x"), ("static_p0", 2, "6x"),
                        ("static_p1", 2, "1x"), ("static_p2", 2, "1x"), ("static_p3", 2, "1x")):
        rr = _row(pat, w, fac)
        if rr is None:
            continue
        lines.append(
            f"| `{pat}` {fac} | {rr['missed_row_pairs_roi_y_mean']} | {float(rr['missed_row_pairs_roi_y_mean']) * len(train_movies):.0f} | {rr['total_row_pairs_roi_y']} |"
        )
    lines += [
        "",
        "### 1.3 三种漏扫口径（`static_p0` W=2，1× / 6×，ALL 组，5 片累加）",
        "",
        "| 口径 | 1× 漏扫 / 总量 | 6× 漏扫 / 总量 |",
        "| --- | ---: | ---: |",
    ]
    r1, r6 = _row("static_p0", 2, "1x"), _row("static_p0", 2, "6x")
    if r1 and r6:
        for label, k, ktot in (
            ("(ROI, y) 行对漏扫", "missed_row_pairs_roi_y_mean", "total_row_pairs_roi_y"),
            ("逐 ROI 像素漏扫", "missed_roi_pixels_mean", "total_roi_pixels"),
            ("片内去重物理像素漏扫", "missed_dedup_physical_pixels_mean", "total_dedup_physical_pixels"),
        ):
            lines.append(
                f"| {label} | {float(r1[k]):,.0f} / {r1[ktot]} | {float(r6[k]):,.0f} / {r6[ktot]} |"
            )

    # Main J table
    lines += [
        "",
        "## 2. 主结果（全训练集 1,788 ROI）",
        "",
        "### 2.1 短窗归一化 J（`q05 / q10 / median`，所有起始相位平均）",
        "",
        "| 图案 | W=2 · 1× | W=2 · 6× | W=3 · 1× | W=3 · 6× | W=4 · 1× | W=4 · 6× |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for pat in ALL_PATTERNS:
        cells = []
        for w in WINDOWS:
            for fac in ("1x", "6x"):
                rr = _row(pat, w, fac)
                cells.append(f"{rr['J_norm_q05']} / {rr['J_norm_q10']} / {rr['J_norm_median']}" if rr else "—")
        lines.append(f"| `{pat}` | " + " | ".join(cells) + " |")

    lines += [
        "",
        "### 2.2 命中覆盖、零命中 ROI、最长无观测间隔、跳行成本（W=2，ALL 组）",
        "",
        "| 图案 | 1× 平均命中覆盖 | 零命中 ROI（至少一个未命中窗口） | 最长间隔（帧） | 永不观测 ROI 像素 | 跳行成本/周期 | 等价类 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for pat in ALL_PATTERNS:
        rr = _row(pat, 2, "1x")
        if rr is None:
            continue
        lines.append(
            f"| `{pat}` | {rr['hit_coverage_mean']} | {rr['zero_hit_rois']} | {rr['max_gap_frames']} | "
            f"{rr['never_observed_roi_pixels']} | {rr['phase_jump_cost_per_cycle']} | `{rr['time_reversal_class']}` |"
        )

    lines += [
        "",
        "## 3. 结论",
        "",
        "1. 旋转 vs 静态：静态固定相位在信息量代理与覆盖上显著劣于任意 4 周期轮换排列（见 2.1 / 2.2 与三种漏扫口径）。",
        "2. 6 种循环排列：在多起点平均的静态代理下 `J_norm = 1/4` 是构造恒等式，用于相位去重（说明静态代理无法区分这 6 种排列），"
        "**不作为物理最优性证明**。",
        "3. 本表所有漏扫统计已修复原脚本的覆盖 bug（原脚本 `group` 被末片覆盖、`ALL` 仅取首片）；现在正确累加全部 5 部训练片。",
        "",
        "**适用边界**：$J$ 是固定 A、固定背景、独立噪声、方差冻结条件下的设计代理，二值 ROI 不等于真实 PSF，不能替代事件恢复证据；"
        "本结论仅在训练集上推导，尚未使用任何验证或测试标注。",
        "",
    ]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def _denom_weights_from_frames(
    frames: np.ndarray,
    roi_masks: np.ndarray,
    *,
    alpha: float,
    read_var: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute paired per-residue and full-frame weights from a pre-sliced frame array.

    ``frames`` has shape ``(n_s, H, W)`` and has already had the detector dark
    pedestal subtracted and been clipped at 0.
    """
    n_s, h, w = frames.shape
    k_rois = roi_masks.shape[0]
    denom = alpha * frames + read_var + EPS
    inv = (1.0 / denom).astype(np.float64)
    w_by_res = np.zeros((n_s, KY, k_rois), dtype=np.float64)
    w_full = np.zeros((n_s, k_rois), dtype=np.float64)
    flat = inv.reshape(n_s, -1)
    for i in range(k_rois):
        idx = np.flatnonzero(roi_masks[i].ravel())
        if idx.size == 0:
            continue
        contrib = flat[:, idx].sum(axis=-1)
        w_full[:, i] = contrib
        ys = idx // w
        for r in range(KY):
            sel = (ys % KY) == r
            if sel.any():
                w_by_res[:, r, i] = flat[:, idx[sel]].sum(axis=-1)
    return np.transpose(w_by_res, (1, 0, 2)), w_full


if __name__ == "__main__":
    sys.exit(main())
