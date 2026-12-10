# Phase 1 CNR and R2-04/R2-05 closure

Zero retraining; existing frozen checkpoints only. All ROI masks are reference/GT-defined.

## dryad_3p
- `ad_recon_staggered_pg_ens3`: n=10, PICP@90=0.8777, FG-ECE=0.0842
  - dense: vessel-bg=2.6530±0.6520; vessel-pool=1.6398±0.2613
  - i0_staggered: vessel-bg=2.3867±0.7218; vessel-pool=1.4773±0.3410
  - i0_gauss: vessel-bg=2.6648±0.7532; vessel-pool=1.4855±0.4279
  - model: vessel-bg=2.7576±0.9345; vessel-pool=1.5332±0.4173
- `unet3d_l1_staggered`: n=10, PICP@90=0.8823, FG-ECE=0.1032
  - dense: vessel-bg=2.6530±0.6520; vessel-pool=1.6398±0.2613
  - i0_staggered: vessel-bg=2.3867±0.7218; vessel-pool=1.4773±0.3410
  - i0_gauss: vessel-bg=2.6648±0.7532; vessel-pool=1.4855±0.4279
  - model: vessel-bg=2.7576±0.9345; vessel-pool=1.5332±0.4173
