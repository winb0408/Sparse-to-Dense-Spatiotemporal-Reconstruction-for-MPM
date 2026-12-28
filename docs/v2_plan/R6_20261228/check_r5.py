"""Recheck published R5 tables and reproduce the R5 weight equation on actual masks.

From the repository root, run python docs/v2_plan/R6_20261228/check_r5.py
on the R5 snapshot plus these documents. Dependencies: NumPy, SciPy.
This is a historical audit. It neither imports the PyTorch model nor tests its fix.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "spur_mpm/v2"))
from sampling import SamplingSpecV2, generate_mask  # noqa: E402

REPORT = ROOT / "reports/v2/r5_20261225"
KEY = ("movie", "ky", "geometry", "photon_factor", "arm")


def read(name):
    with (REPORT / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def index(name):
    rows = read(name)
    out = {tuple(row[k] for k in KEY): row for row in rows}
    require(len(rows) == len(out) == 240, name)
    return out


def tables():
    metrics, counts = index("metrics_per_movie"), index("event_counts")
    require(metrics.keys() == counts.keys(), "key mismatch")
    budget = [r for r in read("temporal_budget") if r["split"] == "test"]
    details = {r["sample_id"]: (int(r["n_rois"]), float(r["fps_hz"])) for r in budget}
    catalog = defaultdict(set)
    f1 = defaultdict(dict)
    for key, count in counts.items():
        row = metrics[key]
        movie, ky, geom, photon, arm = key
        tp, fp, fn, nr, npred = (int(count[k]) for k in ("tp", "fp", "fn", "n_ref", "n_pred"))
        require((tp + fn, tp + fp) == (nr, npred), key)
        require(all(row[k] == count[k] for k in ("mask_sha", "catalog_sha", "source_file")), key)
        require(row["primary_source"] == "test_at_z3" and float(count["z_thresh_pred"]) == 3, key)
        catalog[movie].add((nr, row["catalog_sha"]))
        rois, fps = details[movie]
        expected = (2 * tp / (nr + npred), tp / npred, tp / nr, fp / (rois * 1600 / fps / 60))
        for k, value in zip(("event_f1", "precision", "recall", "fp_per_min_per_cell"), expected):
            require(np.isclose(value, float(row[k]), atol=6e-7, rtol=6e-6), (key, k))
        if ky == "4" and photon == "6" and geom == "psis":
            f1[movie][arm] = expected[0]
    require(len(catalog) == 5 and all(len(v) == 1 for v in catalog.values()), "catalog mismatch")
    require(sum(next(iter(v))[0] for v in catalog.values()) == 27400, "reference count")
    print("240 matched rows, 5 fixed catalogs, 27400 reference events")
    sparse, dense = {}, defaultdict(list)
    for r in budget:
        if r["photon_factor"] != "6x":
            continue
        movie = r["sample_id"]
        if r["arm"] == "dense_every_fourth":
            require(int(r["n_phases"]) == 4, movie)
            dense[movie].append(float(r["event_f1_max"]))
        elif r["arm"] == "T0":
            sparse[movie] = float(r["event_f1"])
    require(f1.keys() == catalog.keys() == sparse.keys() == dense.keys(), "movie mismatch")
    print("movie   delta(T0-best PSIS analytic)   delta(P2 T0-best dense phase/interpolator)")
    for movie, scores in sorted(f1.items()):
        require(len(dense[movie]) == 2, movie)
        best = max(scores[a] for a in ("I0_gauss_psis", "I0_linear_psis", "I0_psis_st"))
        print(movie, round(scores["r5_t0_corrected"] - best, 5),
              round(sparse[movie] - max(dense[movie]), 5))
    for arm in ("r5_t0_corrected", "r5_t1_control", "r5_t2_full"):
        print("ky4 6x", arm, round(mean(v[arm] for v in f1.values()), 5))


def historical_weights():
    rng = np.random.default_rng(42)

    def neighbors(x):
        out = np.zeros_like(x)
        out[:, 1:] += x[:, :-1]
        out[:, :-1] += x[:, 1:]
        return out

    for ky in (2, 4, 8):
        for geometry in ("static", "psis"):
            spec = SamplingSpecV2(axes="TYX", pattern=geometry, ky=ky)
            m = generate_mask((64, 498, 4), spec).astype(float)
            y = m * rng.uniform(0, 4, size=m.shape)
            support = neighbors(m)
            ref = np.where(support > 0, neighbors(y) / np.maximum(support, 1), y)
            robust = m * np.exp(-np.maximum(y - ref, 0) / 0.25)
            require(m.any() and np.array_equal(robust, m), (ky, geometry))
            print("R5 equation", ky, geometry, "adjacent hits", int((m * support).sum()),
                  "max abs(weight-mask)", np.max(np.abs(robust - m)))


if __name__ == "__main__":
    tables()
    historical_weights()
