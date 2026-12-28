# Phase 2 Neurofinder Wave 1

**Targeted subset evaluation**: arm(s) `I0_linear_psis`, `I0_psis_st`, `I0_gauss_psis`, `r5_t1_control`; 40 rows; max_frames=1600; photon factors: 1, 6.
Protocol S1; no model-output-dependent ROI selection. Missing or invalid rows are not imputed.
Dense self-check is the exact clean reference (not an implemented SPARC reconstruction); IRIS-style is a self-built approximate baseline.
ROI PICP and selective MSE/AURC use the same physical-domain ΔF/F transform, non-negative clamp, P20 F0 and F0 floor.
Equal-precision recall and brightness/observed-row strata are validation-frozen diagnostics (see JSON per row).
Test frame counts: {'neurofinder.02.01': 1600, 'neurofinder.01.00': 1600, 'neurofinder.01.01': 1600, 'neurofinder.03.00': 1600, 'neurofinder.04.00': 1600}. Non-finite prediction rows: 0 (see JSON).

| Arm | Status | n (f=1×) | ΔF/F r (med) | Event F1 | Δr_near | CNR_spat_pool | CNR_gt_err (1×) | ROI PICP@90% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `I0_linear_psis` | done | 5 | 0.6458 | 0.4273 | 0.1668 | 0.614 | 3.768 | NA |
| `I0_psis_st` | done | 5 | 0.7469 | 0.4595 | 0.0649 | 0.620 | 6.683 | NA |
| `I0_gauss_psis` | done | 5 | 0.7487 | 0.3819 | 0.0877 | 1.161 | 7.172 | NA |
| `r5_t1_control` | done | 5 | 0.7612 | 0.4148 | 0.0832 | 0.783 | 6.766 | 0.8540 |
