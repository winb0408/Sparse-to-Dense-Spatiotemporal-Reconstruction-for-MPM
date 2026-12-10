# Phase 1 CNR and R2-04/R2-05 closure

Zero retraining; existing frozen checkpoints only. All ROI masks are reference/GT-defined.

## minivess
- `ad_recon_staggered_notopo_ens3`: n=70, PICP@90=0.8975, FG-ECE=0.0753
  - dense: vessel-bg=7.5763±3.8754; vessel-pool=1.6040±0.2552
  - i0_staggered: vessel-bg=7.3399±3.2982; vessel-pool=1.6461±0.2342
  - i0_gauss: vessel-bg=7.9030±2.9014; vessel-pool=1.9441±0.2734
  - model: vessel-bg=9.4029±3.9765; vessel-pool=1.8133±0.2473
- `unet3d_l1_staggered`: n=70, PICP@90=0.8985, FG-ECE=0.1314
  - dense: vessel-bg=7.5763±3.8754; vessel-pool=1.6040±0.2552
  - i0_staggered: vessel-bg=7.3399±3.2982; vessel-pool=1.6461±0.2342
  - i0_gauss: vessel-bg=7.9030±2.9014; vessel-pool=1.9441±0.2734
  - model: vessel-bg=9.4029±3.9765; vessel-pool=1.8133±0.2473
