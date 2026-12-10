"""Expert-GT 3D/2D structural topology metrics for SPUR-MPM v2 (Phase 1 / Gate 1).

Computes:
- Binary Dice and topological 3D/2D clDice
- Skeleton Precision, Recall, and F1 (with configurable Euclidean tolerance)
- Exact Betti numbers (beta_0 components, beta_1 topological loops/handles via
  Euler characteristic) and errors ``delta_beta0``, ``delta_beta1``
- Anisotropic vessel/dendrite radius error in micrometres
- Instance-level 3D dendritic spine detection Precision/Recall/F1 (DeepD3)
- Depth-stratified profiling (e.g., 0-300, 300-600, 600-900 um for Dryad 3P)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import sato, threshold_otsu
from skimage.measure import euler_number, label
from skimage.morphology import skeletonize

__all__ = [
    "dice_score",
    "cldice_score",
    "skeleton_precision_recall",
    "betti_numbers",
    "mean_radius_um",
    "spine_detection_f1",
    "evaluate_mask_topology",
    "segment_reference_anchored",
    "depth_stratified_metrics",
]


def dice_score(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    p = np.asarray(pred_mask, dtype=bool)
    g = np.asarray(gt_mask, dtype=bool)
    inter = float(np.logical_and(p, g).sum())
    denom = float(p.sum() + g.sum())
    if denom == 0.0:
        return 1.0
    return float(2.0 * inter / denom)


def _skel(mask: np.ndarray) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return np.zeros_like(m, dtype=bool)
    sk = np.asarray(skeletonize(m), dtype=bool)
    if m.ndim != 3:
        return sk

    # Safeguard against Lee-94 3D thinning vanishing on exact even-width symmetric prisms
    # (e.g., 2x2 or 4x4 capillaries in skimage >= 0.24): recover medial axis per collapsed component.
    lab, n_comp = label(m, connectivity=3, return_num=True)
    if n_comp == 0:
        return sk
    covered = np.zeros(n_comp + 1, dtype=bool)
    covered[0] = True
    if sk.any():
        covered[lab[sk]] = True
    missing_cids = np.flatnonzero(~covered)
    if missing_cids.size == 0:
        return sk
    slices = ndi.find_objects(lab)
    for cid in missing_cids:
        sl = slices[int(cid) - 1]
        if sl is None:
            continue
        comp = lab[sl] == cid
        # Collapse along the thinnest bounding-box axis and 2D-skeletonize its center slice
        extents = [comp.shape[a] for a in range(3)]
        thin_axis = int(np.argmin(extents))
        mid = extents[thin_axis] // 2
        idx_2d = [slice(None), slice(None), slice(None)]
        idx_2d[thin_axis] = mid
        plane = comp[tuple(idx_2d)]
        sk_plane = np.asarray(skeletonize(plane), dtype=bool)
        if not sk_plane.any():
            sk_plane = plane
        sk_sub = np.zeros_like(comp, dtype=bool)
        sk_sub[tuple(idx_2d)] = sk_plane
        sk[sl] |= sk_sub
    return sk


def cldice_score(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    *,
    pred_skel: np.ndarray | None = None,
    gt_skel: np.ndarray | None = None,
) -> dict[str, float]:
    """Topological centerline Dice (clDice) plus ``tprec`` and ``tsens``."""
    p = np.asarray(pred_mask, dtype=bool)
    g = np.asarray(gt_mask, dtype=bool)
    sp = _skel(p) if pred_skel is None else np.asarray(pred_skel, dtype=bool)
    sg = _skel(g) if gt_skel is None else np.asarray(gt_skel, dtype=bool)
    if not sp.any() and not sg.any():
        return {"cl_dice": 1.0, "tprec": 1.0, "tsens": 1.0}
    if not sp.any() or not sg.any():
        return {"cl_dice": 0.0, "tprec": 0.0, "tsens": 0.0}
    tprec = float(np.logical_and(sp, g).sum() / float(sp.sum()))
    tsens = float(np.logical_and(sg, p).sum() / float(sg.sum()))
    cl = float(2.0 * tprec * tsens / (tprec + tsens)) if (tprec + tsens) > 0 else 0.0
    return {"cl_dice": cl, "tprec": tprec, "tsens": tsens}


def skeleton_precision_recall(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    *,
    tolerance_vox: float = 1.0,
    pred_skel: np.ndarray | None = None,
    gt_skel: np.ndarray | None = None,
) -> dict[str, float]:
    """Skeleton precision, recall, and F1 within Euclidean ``tolerance_vox``."""
    sp = _skel(pred_mask) if pred_skel is None else np.asarray(pred_skel, dtype=bool)
    sg = _skel(gt_mask) if gt_skel is None else np.asarray(gt_skel, dtype=bool)
    if not sp.any() and not sg.any():
        return {"skel_precision": 1.0, "skel_recall": 1.0, "skel_f1": 1.0}
    if not sp.any() or not sg.any():
        return {"skel_precision": 0.0, "skel_recall": 0.0, "skel_f1": 0.0}

    tol = float(tolerance_vox) + 1e-9
    if tol <= 3.0 + 1e-6:
        # Exact mathematical identity: {p : dist_edt(p, S) <= tol} == binary_dilation(S, Euclidean ball(tol))
        rad = int(np.floor(tol))
        grid = np.ogrid[tuple(slice(-rad, rad + 1) for _ in range(sp.ndim))]
        dist2 = sum(g * g for g in grid)
        ball = dist2 <= (tol * tol)
        near_gt = ndi.binary_dilation(sg, structure=ball)
        near_pred = ndi.binary_dilation(sp, structure=ball)
        prec = float(near_gt[sp].mean())
        rec = float(near_pred[sg].mean())
    else:
        d_to_gt = ndi.distance_transform_edt(~sg)
        d_to_pred = ndi.distance_transform_edt(~sp)
        prec = float((d_to_gt[sp] <= tol).mean())
        rec = float((d_to_pred[sg] <= tol).mean())
    f1 = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"skel_precision": prec, "skel_recall": rec, "skel_f1": f1}


def betti_numbers(mask: np.ndarray) -> dict[str, int]:
    """Compute Betti numbers ``beta_0`` (components), ``beta_1`` (loops), ``beta_2`` (cavities).

    Uses 26-connectivity for 3D foreground (6-connectivity for background cavities)
    and 8-connectivity for 2D foreground (4-connectivity for background holes),
    combined with exact Euler characteristic ``chi = beta_0 - beta_1 + beta_2``.
    """
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return {"beta0": 0, "beta1": 0, "beta2": 0, "euler": 0}

    # Pad with a 1-voxel False border so exterior background is a single component
    padded = np.pad(m, pad_width=1, mode="constant", constant_values=False)

    if m.ndim == 2:
        _, b0 = label(padded, connectivity=2, return_num=True)
        _, bg_comp = label(~padded, connectivity=1, return_num=True)
        b1 = max(0, int(bg_comp) - 1)
        chi = int(euler_number(padded, connectivity=2))
        return {"beta0": int(b0), "beta1": int(b1), "beta2": 0, "euler": chi}

    if m.ndim == 3:
        _, b0 = label(padded, connectivity=3, return_num=True)
        _, bg_comp = label(~padded, connectivity=1, return_num=True)
        b2 = max(0, int(bg_comp) - 1)  # enclosed cavities not touching exterior border
        chi = int(euler_number(padded, connectivity=3))
        b1 = max(0, int(b0) + int(b2) - chi)
        return {"beta0": int(b0), "beta1": int(b1), "beta2": int(b2), "euler": chi}

    raise ValueError(f"Expected 2D or 3D mask, got {m.ndim}D")


def mean_radius_um(
    mask: np.ndarray,
    *,
    voxel_um: tuple[float, ...] = (1.0, 1.0, 1.0),
    skel: np.ndarray | None = None,
) -> float:
    """Mean anisotropic Euclidean half-width along the skeleton (micrometres)."""
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return 0.0
    sk = _skel(m) if skel is None else np.asarray(skel, dtype=bool)
    if not sk.any():
        return 0.0
    scales = tuple(float(v) for v in voxel_um[-m.ndim :])
    edt = ndi.distance_transform_edt(m, sampling=scales)
    return float(edt[sk].mean())


def spine_detection_f1(
    pred_spine_mask: np.ndarray,
    gt_spine_mask: np.ndarray,
    *,
    match_dist_vox: float = 3.0,
) -> dict[str, float]:
    """Instance-level 3D/2D dendritic spine detection Precision/Recall/F1 (DeepD3).

    Matches predicted and GT connected-component centroids greedily by ascending
    Euclidean distance within ``match_dist_vox`` (1-to-1 bipartite matching).
    """
    pm = np.asarray(pred_spine_mask, dtype=bool)
    gm = np.asarray(gt_spine_mask, dtype=bool)
    plab, n_pred = label(pm, connectivity=pm.ndim, return_num=True)
    glab, n_gt = label(gm, connectivity=gm.ndim, return_num=True)

    if n_pred == 0 and n_gt == 0:
        return {
            "spine_precision": 1.0,
            "spine_recall": 1.0,
            "spine_f1": 1.0,
            "n_pred_spines": 0.0,
            "n_gt_spines": 0.0,
        }
    if n_pred == 0 or n_gt == 0:
        return {
            "spine_precision": 0.0,
            "spine_recall": 0.0,
            "spine_f1": 0.0,
            "n_pred_spines": float(n_pred),
            "n_gt_spines": float(n_gt),
        }

    p_cents = np.asarray(ndi.center_of_mass(pm, plab, range(1, n_pred + 1)), dtype=np.float64)
    g_cents = np.asarray(ndi.center_of_mass(gm, glab, range(1, n_gt + 1)), dtype=np.float64)

    dists = np.linalg.norm(p_cents[:, None, :] - g_cents[None, :, :], axis=-1)
    pairs = []
    for i in range(n_pred):
        for j in range(n_gt):
            if dists[i, j] <= float(match_dist_vox):
                pairs.append((float(dists[i, j]), i, j))
    pairs.sort(key=lambda t: t[0])

    used_p, used_g = set(), set()
    tp = 0
    for _, i, j in pairs:
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            tp += 1

    prec = float(tp / n_pred)
    rec = float(tp / n_gt)
    f1 = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "spine_precision": prec,
        "spine_recall": rec,
        "spine_f1": f1,
        "n_pred_spines": float(n_pred),
        "n_gt_spines": float(n_gt),
    }


def evaluate_mask_topology(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    *,
    voxel_um: tuple[float, ...] = (1.0, 1.0, 1.0),
    tolerance_vox: float = 1.0,
    gt_cache: dict[str, object] | None = None,
    compute_radius: bool = True,
) -> dict[str, float]:
    """Full structural topology suite comparing ``pred_mask`` against ``gt_mask``."""
    pm = np.asarray(pred_mask, dtype=bool)
    gm = np.asarray(gt_mask, dtype=bool)
    sp = _skel(pm)
    sg = gt_cache["skel"] if (gt_cache and "skel" in gt_cache) else _skel(gm)

    out: dict[str, float] = {"dice": dice_score(pm, gm)}
    cl = cldice_score(pm, gm, pred_skel=sp, gt_skel=sg)  # type: ignore[arg-type]
    out.update(cl)
    out["cldice"] = cl["cl_dice"]
    out.update(skeleton_precision_recall(pm, gm, tolerance_vox=tolerance_vox, pred_skel=sp, gt_skel=sg))  # type: ignore[arg-type]

    bp = betti_numbers(pm)
    bg = gt_cache["betti"] if (gt_cache and "betti" in gt_cache) else betti_numbers(gm)
    out["beta0_pred"] = float(bp["beta0"])
    out["beta0_gt"] = float(bg["beta0"])  # type: ignore[index]
    out["delta_beta0"] = float(abs(bp["beta0"] - bg["beta0"]))  # type: ignore[index]
    out["beta1_pred"] = float(bp["beta1"])
    out["beta1_gt"] = float(bg["beta1"])  # type: ignore[index]
    out["delta_beta1"] = float(abs(bp["beta1"] - bg["beta1"]))  # type: ignore[index]

    if compute_radius:
        rp = mean_radius_um(pm, voxel_um=voxel_um, skel=sp)
        rg = float(gt_cache["radius_um"]) if (gt_cache and "radius_um" in gt_cache) else mean_radius_um(gm, voxel_um=voxel_um, skel=sg)  # type: ignore[arg-type]
        out["pred_radius_um"] = rp
        out["gt_radius_um"] = rg
        out["radius_abs_err_um"] = abs(rp - rg)
        out["radius_rel_err"] = abs(rp - rg) / rg if rg > 1e-8 else float("nan")
    return out


def segment_reference_anchored(
    pred_img: np.ndarray,
    ref_img: np.ndarray,
    *,
    gt_mask: np.ndarray | None = None,
    method: str = "vesselness_otsu",
    sigmas: tuple[float, ...] = (1.0, 2.0, 3.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Produce comparable binary masks for ``pred_img`` and ``ref_img`` with zero test leakage.

    - If an expert ``gt_mask`` is supplied (MiniVess / DeepD3), the intensity threshold
      is anchored strictly from ``ref_img`` foreground/background medians defined by
      ``gt_mask`` and applied identically to ``pred_img`` (and ``gt_mask`` is returned
      as the reference mask).
    - Otherwise (Dryad 3P vessels), applies per-plane Sato tubular filter + Otsu
      fitted strictly on ``ref_img`` and applied identically to ``pred_img``.
    """
    p = np.asarray(pred_img, dtype=np.float32)
    r = np.asarray(ref_img, dtype=np.float32)

    if gt_mask is not None:
        gm = np.asarray(gt_mask, dtype=bool)
        if gm.any() and (~gm).any():
            thr = 0.5 * (float(np.median(r[gm])) + float(np.median(r[~gm])))
        else:
            thr = float(np.median(r))
        return (p >= thr), gm

    def _resp_2d(img2d: np.ndarray) -> np.ndarray:
        if method == "intensity_otsu":
            return img2d
        return sato(img2d, sigmas=sigmas, black_ridges=False).astype(np.float32)

    same_input = pred_img is ref_img
    if p.ndim == 2:
        rr = _resp_2d(r)
        pp = rr if same_input else _resp_2d(p)
        thr = float(threshold_otsu(rr)) if np.ptp(rr) > 1e-8 else float(rr.max() + 1.0)
        rm = rr > thr
        return (rm.copy() if same_input else (pp > thr)), rm

    pm_out = np.zeros(p.shape, dtype=bool)
    rm_out = np.zeros(r.shape, dtype=bool)

    def _seg_slice(z: int) -> tuple[int, np.ndarray | None, np.ndarray | None]:
        rr = _resp_2d(r[z])
        if np.ptp(rr) <= 1e-8:
            return z, None, None
        thr = float(threshold_otsu(rr))
        rm_z = rr > thr
        pm_z = rm_z if same_input else (_resp_2d(p[z]) > thr)
        return z, pm_z, rm_z

    if p.shape[0] >= 16 and method != "intensity_otsu":
        with ThreadPoolExecutor(max_workers=min(16, p.shape[0])) as ex:
            for z, pm_z, rm_z in ex.map(_seg_slice, range(p.shape[0])):
                if pm_z is not None and rm_z is not None:
                    pm_out[z] = pm_z
                    rm_out[z] = rm_z
    else:
        for z in range(p.shape[0]):
            _, pm_z, rm_z = _seg_slice(z)
            if pm_z is not None and rm_z is not None:
                pm_out[z] = pm_z
                rm_out[z] = rm_z
    return pm_out, rm_out


def depth_stratified_metrics(
    pred_img: np.ndarray,
    ref_img: np.ndarray,
    *,
    obs_mask: np.ndarray | None = None,
    pred_mask: np.ndarray | None = None,
    gt_mask: np.ndarray | None = None,
    z_step_um: float = 5.0,
    voxel_um: tuple[float, float, float] = (5.0, 0.98, 0.98),
    bands_um: tuple[tuple[float, float], ...] = ((0.0, 300.0), (300.0, 600.0), (600.0, 900.0)),
    data_range: float = 1.0,
) -> list[dict[str, float]]:
    """Compute image and topology metrics stratified by imaging depth (e.g., 0-300/300-600/600-900 um)."""
    from spur_mpm.v2.metrics.image import evaluate_image_metrics

    z_len = pred_img.shape[0]
    depths = np.arange(z_len, dtype=np.float64) * float(z_step_um)
    rows: list[dict[str, float]] = []

    for lo, hi in bands_um:
        idx = np.flatnonzero((depths >= lo) & (depths < hi))
        if idx.size == 0:
            continue
        sl = slice(int(idx[0]), int(idx[-1]) + 1)
        m_obs = obs_mask[sl] if obs_mask is not None else None
        row = {
            "z_lo_um": float(lo),
            "z_hi_um": float(hi),
            "n_planes": float(idx.size),
        }
        row.update(evaluate_image_metrics(pred_img[sl], ref_img[sl], obs_mask=m_obs, data_range=data_range))
        if pred_mask is not None and gt_mask is not None:
            row.update(evaluate_mask_topology(pred_mask[sl], gt_mask[sl], voxel_um=voxel_um))
        rows.append(row)
    return rows
