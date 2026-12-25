#!/usr/bin/env python3
"""Cheap R4-06a overlay artifacts for neurofinder.04.00 (the 53/235 vs 0/235 story):
compute the frozen-parameter detections + one representative frame for:
  - Dense_self_check (obs-only normalized dense movie, CPU)
  - I0_static, I0_psis_st, I0_gauss_psis (CPU from _prepare)
  - ad_recon_func_psis_ky4 (single GPU forward, ~5 min)
  - unet3d_l1_psis_ky4, lp6x_ad_recon_pg_dc (single GPU forward each, ~5 min)
Saves small NPZ: frame (peak frame of dense ref), dets centroids/areas/matched flags, expert centroids.
Writes to /ssd2/.../r4_20261223/r4_06a_overlay_04_00.npz (small, ~1MB).
"""
from __future__ import annotations
import sys, json, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, '/ssd1/wjb/SPUR-MPM')
from spur_mpm.v2.scripts.run_r4_06a_soma_eval import (
    _prepare, _detect_masks, _ref_list_from_masks, _load_checkpoint,
    FROZEN_PARAMS, FROZEN_MATCH, _methods_for_movie,
)
from spur_mpm.v2.metrics.soma_detection import match_somas, evaluate_detection, score_map, detect_from_score
from spur_mpm.v2.sampling import SamplingSpecV2, interpolate_sparse, gaussian_smooth_baseline
from spur_mpm.v2.data.io import read_neurofinder_rois, apply_robust_norm
from spur_mpm.v2.data.func_dataset import fit_movie_obs_norm
from spur_mpm.v2.sampling import generate_mask, apply_mask
from spur_mpm.v2.evaluate import infer_tiled_axis0

def main():
    out_p = Path('/ssd2/wjb/SPUR_MPM_v2_ssd2/r4_runs_20261223/r4_06a_overlay_04_00.npz')
    assert out_p.parent.exists()
    recs = {r['sample_id']: r for r in json.loads(Path('/ssd1/wjb/SPUR-MPM/cache_v2/splits/neurofinder_records.json').read_text())['records']}
    rec = recs['neurofinder.04.00']
    raw = np.asarray(np.load(rec['noisy_path'], mmap_mode='r')[:1600], dtype=np.float32)
    h, w = raw.shape[1:]
    masks = read_neurofinder_rois(rec['regions_path'], (h, w))
    refs = _ref_list_from_masks(masks)
    pixel_um = float(rec.get('pixel_um', 1.0))
    psis = SamplingSpecV2(axes='TYX', pattern='psis', ky=4, kz=1)
    static = SamplingSpecV2(axes='TYX', pattern='static', ky=4, kz=1)
    prep_s = _prepare(raw, static, pixel_um)
    prep_p = _prepare(raw, psis, pixel_um)
    st = prep_p['norm_stats']
    ref_norm = apply_robust_norm(raw, st, clip_min=-0.2, clip_max=4.0)
    movie_norm_for_dense = apply_mask(ref_norm, prep_p['mask'])
    methods = {
        'Dense_self_check': ref_norm,
        'I0_static': prep_s['i0'],
        'I0_psis_st': interpolate_sparse(prep_p['y_obs'], prep_p['mask'], axes='TYX', temporal_blend=0.5),
        'I0_gauss_psis': gaussian_smooth_baseline(prep_p['i0'], (0.8, 0.8, 0.8)),
    }
    # GPU arms
    dev = torch.device('cuda')
    runs = Path('/ssd1/wjb/SPUR-MPM/runs_v2/phase2_neurofinder')
    ckpts = {
        'ad_recon_func_psis_ky4': runs / 'ad_recon_func_psis_ky4__s0/best.pt',
    }
    models = {k: _load_checkpoint(p, dev) for k, p in ckpts.items()}
    inp = {'mask': prep_p['mask'], 'y_obs': prep_p['y_obs'], 'i0': prep_p['i0'], 'dist': prep_p['dist']}
    for arm, model in models.items():
        t0 = time.time()
        out = infer_tiled_axis0(model, prep_p['y_obs'], psis, dev,
                                window_d=64, overlap_d=16, tile_xy=192, overlap_xy=32,
                                voxel_um=(1.0, pixel_um, pixel_um), amp=True, precomputed_inputs=inp)
        methods[arm] = out['mu'].astype(np.float32)
        print(f'{arm} forward {time.time()-t0:.1f}s', flush=True)
        model.to('cpu'); del model; torch.cuda.empty_cache()
    # peak frame of dense ref (same convention as eval previews: peak of curated? use argmax of mean)
    peak = int(np.argmax(ref_norm.mean(axis=(1, 2))))
    print('peak frame', peak, flush=True)
    # expert centroids
    exp = np.asarray([r['centroid_yx'] for r in refs], dtype=np.float32)
    store = {'peak_frame': np.int64(peak), 'ref_frame': ref_norm[peak].astype(np.float32),
             'expert_y': exp[:, 0], 'expert_x': exp[:, 1]}
    for name, mov in methods.items():
        t0 = time.time()
        dets, dmask = _detect_masks(mov, FROZEN_PARAMS)
        ev = evaluate_detection(dets, refs, **FROZEN_MATCH)
        m = match_somas(dets, refs, **FROZEN_MATCH)
        print(f'{name}: det={len(dets)} tp={ev["tp"]}/{len(refs)} f1={ev["f1"]:.3f} ({time.time()-t0:.1f}s)', flush=True)
        cy = np.asarray([d['centroid_yx'][0] for d in dets], dtype=np.float32)
        cx = np.asarray([d['centroid_yx'][1] for d in dets], dtype=np.float32)
        are = np.asarray([d['area'] for d in dets], dtype=np.float32)
        matched = np.asarray([i in m['pred_matched'] for i in range(len(dets))], dtype=bool)
        store[f'{name}__frame'] = mov[peak].astype(np.float32)
        store[f'{name}__det_y'] = cy; store[f'{name}__det_x'] = cx
        store[f'{name}__det_area'] = are; store[f'{name}__det_matched'] = matched
        store[f'{name}__n_det'] = np.int64(len(dets)); store[f'{name}__n_tp'] = np.int64(ev['tp'])
    np.savez_compressed(out_p, **store)
    print('wrote', out_p, out_p.stat().st_size)

if __name__ == '__main__':
    main()
