"""R4-06a unit tests: deterministic automatic soma detector and object matching."""
from __future__ import annotations

import numpy as np

from spur_mpm.v2.metrics.soma_detection import (
    SomaDetectorParams,
    detect_somas,
    evaluate_detection,
)


def _synth_movie(t=80, h=48, w=48, n_trials=1):
    rng = np.random.default_rng(0)
    tt = np.arange(t, dtype=np.float32)
    tr = np.exp(-0.5 * ((tt - 25) / 2.5) ** 2) + 0.6 * np.exp(-0.5 * ((tt - 55) / 2.5) ** 2)
    mov = np.full((t, h, w), 1.0, dtype=np.float32)
    centers = [(12, 12), (30, 30), (12, 34)]
    for cy, cx in centers:
        mov[:, cy - 4:cy + 4, cx - 4:cx + 4] += 4.0 * tr[:, None, None]
    mov += rng.normal(0, 0.15, size=mov.shape).astype(np.float32)
    return mov, centers


def _gt_masks(h, w, centers, r=4):
    masks = np.zeros((len(centers), h, w), dtype=bool)
    for i, (cy, cx) in enumerate(centers):
        masks[i, cy - r:cy + r, cx - r:cx + r] = True
    return masks


def _ref_list(masks):
    out = []
    for i, m in enumerate(masks):
        ys, xs = np.nonzero(m)
        out.append({
            "label": i + 1, "area": int(m.sum()),
            "centroid_yx": [float(ys.mean()), float(xs.mean())],
            "bbox": [int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1],
            "mask": m[ys.min():ys.max() + 1, xs.min():xs.max() + 1],
        })
    return out


def test_detector_is_deterministic_and_finds_somata():
    mov, centers = _synth_movie()
    p = SomaDetectorParams(score_threshold=1.2, min_area=15, max_area=200, min_distance=5)
    a = detect_somas(mov, p)
    b = detect_somas(mov.copy(), p)
    assert len(a) == len(b) and len(a) >= 2
    assert [(x["centroid_yx"], x["area"]) for x in a] == [(x["centroid_yx"], x["area"]) for x in b]
    refs = _ref_list(_gt_masks(48, 48, centers))
    ev = evaluate_detection(a, refs, iou_threshold=0.2, centroid_dist_px=6.0)
    assert ev["recall"] >= 0.66 and ev["precision"] >= 0.5
    assert np.isfinite(ev["f1"])


def test_detector_handles_flat_movie_and_missed_cells():
    flat = np.zeros((20, 24, 24), dtype=np.float32)
    assert detect_somas(flat, SomaDetectorParams(score_threshold=5.0)) == []
    mov, centers = _synth_movie()
    p = SomaDetectorParams(score_threshold=1.2, min_area=15, max_area=200, min_distance=5)
    refs = _ref_list(_gt_masks(48, 48, centers))
    # detection with only 1 of 3 somata visible -> recall must reflect misses
    one = np.zeros_like(mov)
    one[:, 8:16, 8:16] = mov[:, 8:16, 8:16]
    ev = evaluate_detection(detect_somas(one, p), refs, iou_threshold=0.2, centroid_dist_px=6.0)
    assert ev["recall"] < 0.5 and ev["n_ref"] == 3
