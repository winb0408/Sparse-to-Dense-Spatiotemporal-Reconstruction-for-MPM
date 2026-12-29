# Phase 2 Neurofinder Wave 1

**Targeted subset evaluation**: arm(s) `I0_linear_psis`, `I0_psis_st`, `I0_gauss_psis`, `I0_static`, `I0_gauss_static`, `unet3d_l1_psis_ky4`, `r5_t0_corrected`; 70 rows; max_frames=1600; photon factors: 1, 6.
Protocol S1; no model-output-dependent ROI selection. Missing or invalid rows are not imputed.
Dense self-check is the exact clean reference (not an implemented SPARC reconstruction); IRIS-style is a self-built approximate baseline.
ROI PICP and selective MSE/AURC use the same physical-domain ΔF/F transform, non-negative clamp, P20 F0 and F0 floor.
Equal-precision recall and brightness/observed-row strata are validation-frozen diagnostics (see JSON per row).
Test frame counts: {'neurofinder.02.01': 1600, 'neurofinder.01.00': 1600, 'neurofinder.01.01': 1600, 'neurofinder.03.00': 1600, 'neurofinder.04.00': 1600}. Non-finite prediction rows: 0 (see JSON).

| Arm | Status | n (f=1×) | ΔF/F r (med) | Event F1 | Δr_near | CNR_spat_pool | CNR_gt_err (1×) | ROI PICP@90% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `I0_linear_psis` | done | 5 | 0.7812 | 0.5219 | 0.1143 | 0.728 | 5.634 | NA |
| `I0_psis_st` | done | 5 | 0.8324 | 0.5367 | 0.0374 | 0.679 | 8.520 | NA |
| `I0_gauss_psis` | done | 5 | 0.8198 | 0.5090 | 0.0388 | 1.076 | 8.524 | NA |
| `I0_static` | done | 5 | 0.7860 | 0.5307 | 0.1139 | 0.701 | 5.742 | NA |
| `I0_gauss_static` | done | 5 | 0.8211 | 0.5080 | 0.0403 | 1.024 | 8.527 | NA |
| `unet3d_l1_psis_ky4` | done | 5 | 0.8425 | 0.4786 | 0.0732 | 0.694 | 6.942 | 0.8279 |
| `r5_t0_corrected` | done | 5 | 0.8403 | 0.5182 | 0.0908 | 0.573 | 8.307 | 0.8968 |
