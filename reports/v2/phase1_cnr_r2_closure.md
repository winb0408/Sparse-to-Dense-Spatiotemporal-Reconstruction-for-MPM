# Phase 1 CNR and R2-04/R2-05 closure

Zero retraining; reference/GT-only ROI selection; Dense Ref and I0 controls are retained alongside each model arm.

## dryad_3p
- `ad_recon_staggered_pg_ens3`: n=10, PICP@90=0.8777
  - dense: vessel-bg=2.6530±0.6520; vessel-pool=1.6398±0.2613
  - i0_staggered: vessel-bg=2.3867±0.7218; vessel-pool=1.4773±0.3410
  - i0_gauss: vessel-bg=2.6648±0.7532; vessel-pool=1.4855±0.4279
  - model: vessel-bg=2.7576±0.9345; vessel-pool=1.5332±0.4173
- `unet3d_l1_staggered`: n=10, PICP@90=0.8823
  - dense: vessel-bg=2.6530±0.6520; vessel-pool=1.6398±0.2613
  - i0_staggered: vessel-bg=2.3867±0.7218; vessel-pool=1.4773±0.3410
  - i0_gauss: vessel-bg=2.6648±0.7532; vessel-pool=1.4855±0.4279
  - model: vessel-bg=2.7576±0.9345; vessel-pool=1.5332±0.4173
## minivess
- `ad_recon_staggered_notopo_ens3`: n=70, PICP@90=0.8975
  - dense: vessel-bg=7.5763±3.8754; vessel-pool=1.6040±0.2552
  - i0_staggered: vessel-bg=7.3399±3.2982; vessel-pool=1.6461±0.2342
  - i0_gauss: vessel-bg=7.9030±2.9014; vessel-pool=1.9441±0.2734
  - model: vessel-bg=9.4029±3.9765; vessel-pool=1.8133±0.2473
- `unet3d_l1_staggered`: n=70, PICP@90=0.8985
  - dense: vessel-bg=7.5763±3.8754; vessel-pool=1.6040±0.2552
  - i0_staggered: vessel-bg=7.3399±3.2982; vessel-pool=1.6461±0.2342
  - i0_gauss: vessel-bg=7.9030±2.9014; vessel-pool=1.9441±0.2734
  - model: vessel-bg=9.4029±3.9765; vessel-pool=1.8133±0.2473
