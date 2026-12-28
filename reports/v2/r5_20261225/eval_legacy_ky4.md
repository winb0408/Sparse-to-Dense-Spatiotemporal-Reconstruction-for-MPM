# Phase 2 Neurofinder Wave 1

**Targeted subset evaluation**: arm(s) `unet3d_l1_psis_ky4`, `r4_05_mixed_ad_recon_pg_dc`; 20 rows; max_frames=1600; photon factors: 1, 6.
Protocol S1; no model-output-dependent ROI selection. Missing or invalid rows are not imputed.
Dense self-check is the exact clean reference (not an implemented SPARC reconstruction); IRIS-style is a self-built approximate baseline.
ROI PICP and selective MSE/AURC use the same physical-domain ΔF/F transform, non-negative clamp, P20 F0 and F0 floor.
Equal-precision recall and brightness/observed-row strata are validation-frozen diagnostics (see JSON per row).
Test frame counts: {'neurofinder.02.01': 1600, 'neurofinder.01.00': 1600, 'neurofinder.01.01': 1600, 'neurofinder.03.00': 1600, 'neurofinder.04.00': 1600}. Non-finite prediction rows: 0 (see JSON).

| Arm | Status | n (f=1×) | ΔF/F r (med) | Event F1 | Δr_near | CNR_spat_pool | CNR_gt_err (1×) | ROI PICP@90% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `unet3d_l1_psis_ky4` | done | 5 | 0.8425 | 0.4786 | 0.0732 | 0.694 | 6.942 | 0.8279 |
| `r4_05_mixed_ad_recon_pg_dc` | done | 5 | 0.8357 | 0.5098 | 0.0659 | 0.597 | 8.185 | 0.8932 |
