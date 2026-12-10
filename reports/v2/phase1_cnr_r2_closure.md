# Phase 1 CNR and R2-04/R2-05 closure

Zero retraining; existing frozen checkpoints only. All ROI masks are reference/GT-defined.

## dryad_3p
- `ad_recon_staggered_pg_ens3`: n=10, PICP@90=0.8774, FG-PICP@90=0.7945, BG-PICP@90=0.8912, FG-ECE=0.0837, BG-ECE=0.1163
  - dense: vessel-bg=2.6530±0.6520; vessel-pool=1.6398±0.2613
  - i0_staggered: vessel-bg=2.3867±0.7218; vessel-pool=1.4773±0.3410
  - i0_gauss: vessel-bg=2.6648±0.7532; vessel-pool=1.4855±0.4279
  - model: vessel-bg=2.7559±0.9320; vessel-pool=1.5336±0.4180
  - model depth-strata vessel-bg: 0-300um=3.7319±0.8657; 300-600um=3.8228±1.2188; 600-900um=1.4890±0.8240
- `unet3d_l1_staggered`: n=10, PICP@90=0.8822, FG-PICP@90=0.8331, BG-PICP@90=0.8448, FG-ECE=0.1029, BG-ECE=0.1075
  - dense: vessel-bg=2.6530±0.6520; vessel-pool=1.6398±0.2613
  - i0_staggered: vessel-bg=2.3867±0.7218; vessel-pool=1.4773±0.3410
  - i0_gauss: vessel-bg=2.6648±0.7532; vessel-pool=1.4855±0.4279
  - model: vessel-bg=2.7705±0.9359; vessel-pool=1.5399±0.4236
  - model depth-strata vessel-bg: 0-300um=3.7408±0.8695; 300-600um=3.8449±1.2308; 600-900um=1.5057±0.8330
## minivess
- `ad_recon_staggered_notopo_ens3`: n=70, PICP@90=0.8975, FG-PICP@90=0.8506, BG-PICP@90=0.8538, FG-ECE=0.0753, BG-ECE=0.2047
  - dense: vessel-bg=7.5763±3.8754; vessel-pool=1.6040±0.2552
  - i0_staggered: vessel-bg=7.3399±3.2982; vessel-pool=1.6461±0.2342
  - i0_gauss: vessel-bg=7.9030±2.9014; vessel-pool=1.9441±0.2734
  - model: vessel-bg=9.4029±3.9765; vessel-pool=1.8133±0.2473
  - model depth-strata vessel-bg: 0-300um=9.4966±4.1147; 300-600um=8.4732±2.9222
- `unet3d_l1_staggered`: n=70, PICP@90=0.8985, FG-PICP@90=0.6042, BG-PICP@90=0.8416, FG-ECE=0.1314, BG-ECE=0.2693
  - dense: vessel-bg=7.5763±3.8754; vessel-pool=1.6040±0.2552
  - i0_staggered: vessel-bg=7.3399±3.2982; vessel-pool=1.6461±0.2342
  - i0_gauss: vessel-bg=7.9030±2.9014; vessel-pool=1.9441±0.2734
  - model: vessel-bg=9.3220±3.9921; vessel-pool=1.7804±0.2436
  - model depth-strata vessel-bg: 0-300um=9.4203±4.1398; 300-600um=8.3536±2.9554
