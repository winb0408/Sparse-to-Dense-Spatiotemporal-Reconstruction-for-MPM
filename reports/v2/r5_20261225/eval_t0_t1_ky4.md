# Phase 2 Neurofinder Wave 1

**Targeted subset evaluation**: arm(s) `r5_t0_corrected`, `r5_t1_control`; 20 rows; max_frames=1600; photon factors: 1, 6.
Protocol S1; no model-output-dependent ROI selection. Missing or invalid rows are not imputed.
Dense self-check is the exact clean reference (not an implemented SPARC reconstruction); IRIS-style is a self-built approximate baseline.
ROI PICP and selective MSE/AURC use the same physical-domain ΔF/F transform, non-negative clamp, P20 F0 and F0 floor.
Equal-precision recall and brightness/observed-row strata are validation-frozen diagnostics (see JSON per row).
Test frame counts: {'neurofinder.02.01': 1600, 'neurofinder.01.00': 1600, 'neurofinder.01.01': 1600, 'neurofinder.03.00': 1600, 'neurofinder.04.00': 1600}. Non-finite prediction rows: 0 (see JSON).

| Arm | Status | n (f=1×) | ΔF/F r (med) | Event F1 | Δr_near | CNR_spat_pool | CNR_gt_err (1×) | ROI PICP@90% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `r5_t0_corrected` | done | 5 | 0.8403 | 0.5186 | 0.0907 | 0.573 | 8.307 | 0.8968 |
| `r5_t1_control` | done | 5 | 0.8271 | 0.4703 | 0.0857 | 0.759 | 7.826 | 0.8695 |
