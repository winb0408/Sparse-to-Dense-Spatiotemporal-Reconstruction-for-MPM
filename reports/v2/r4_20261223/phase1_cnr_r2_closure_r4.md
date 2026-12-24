# Phase 1 CNR and R2-04/R2-05 closure

Zero retraining; existing frozen checkpoints only. All ROI masks are reference/GT-defined.
P0-2: global, reference FG/BG, Mondrian predicted-brightness FG/BG, and observed/missing PICP all come from the same interval hit map, so each stratification reconstructs the global coverage by denominator-weighted mean; width (mean/median/P90) is reported alongside.
P0-3: `I0 + opt Gauss` sigma is selected once per fold on validation volumes only (`gauss_selection_split=val`); no test reference is used for Gaussian parameter selection.

## dryad_3p
- Fold validation-selected Gaussian sigma (`sigma_z, sigma_xy, sigma_xy`, selection split `val`): fold 0=(1.0, 1.0, 1.0) (val n=4, val PSNR=24.25); fold 1=(1.0, 1.0, 1.0) (val n=2, val PSNR=29.05); fold 2=(1.0, 0.7, 0.7) (val n=4, val PSNR=25.58)
- `ad_recon_staggered_pg_ens3`: n=10, PICP@90=0.8777, FG-PICP@90=0.8038, BG-PICP@90=0.8924, Mondrian-FG=0.8980, Mondrian-BG=0.9022, width mean/median/P90=0.0991/0.1027/0.1584, FG-ECE=0.0840, BG-ECE=0.1164
  - observed/missing PICP@90: missing=0.8369, observed=0.9999
  - dense: vessel-bg=2.6530±0.6520; vessel-pool=1.6398±0.2613
  - i0_staggered: vessel-bg=2.3867±0.7218; vessel-pool=1.4773±0.3410
  - i0_gauss: vessel-bg=2.6234±0.7146; vessel-pool=1.4743±0.4106
  - model: vessel-bg=2.7576±0.9345; vessel-pool=1.5332±0.4173
  - model depth-strata vessel-bg: 0-300um=3.7333±0.8689; 300-600um=3.8175±1.2151; 600-900um=1.4930±0.8186
- `unet3d_l1_staggered`: n=10, PICP@90=0.8823, FG-PICP@90=0.7835, BG-PICP@90=0.9016, Mondrian-FG=0.8758, Mondrian-BG=0.9141, width mean/median/P90=0.1240/0.1188/0.1446, FG-ECE=0.1032, BG-ECE=0.1074
  - observed/missing PICP@90: missing=0.8430, observed=1.0000
  - dense: vessel-bg=2.6530±0.6520; vessel-pool=1.6398±0.2613
  - i0_staggered: vessel-bg=2.3867±0.7218; vessel-pool=1.4773±0.3410
  - i0_gauss: vessel-bg=2.6234±0.7146; vessel-pool=1.4743±0.4106
  - model: vessel-bg=2.7726±0.9395; vessel-pool=1.5399±0.4232
  - model depth-strata vessel-bg: 0-300um=3.7344±0.8717; 300-600um=3.8400±1.2265; 600-900um=1.5141±0.8283
## minivess
- Fold validation-selected Gaussian sigma (`sigma_z, sigma_xy, sigma_xy`, selection split `val`): fold 0=(0.3, 1.0, 1.0) (val n=14, val PSNR=27.33); fold 1=(0.6, 1.0, 1.0) (val n=14, val PSNR=26.00); fold 2=(0.3, 1.4, 1.4) (val n=14, val PSNR=26.56); fold 3=(0.6, 1.0, 1.0) (val n=14, val PSNR=26.66); fold 4=(0.6, 0.7, 0.7) (val n=14, val PSNR=29.67)
- `ad_recon_staggered_notopo_ens3`: n=70, PICP@90=0.8975, FG-PICP@90=0.8500, BG-PICP@90=0.9009, Mondrian-FG=0.9026, Mondrian-BG=0.9120, width mean/median/P90=0.0538/0.0395/0.0900, FG-ECE=0.0753, BG-ECE=0.2047
  - observed/missing PICP@90: missing=0.8635, observed=0.9996
  - dense: vessel-bg=7.5763±3.8754; vessel-pool=1.6040±0.2552
  - i0_staggered: vessel-bg=7.3399±3.2982; vessel-pool=1.6461±0.2342
  - i0_gauss: vessel-bg=8.0458±2.5781; vessel-pool=1.9356±0.2526
  - model: vessel-bg=9.4030±3.9765; vessel-pool=1.8133±0.2473
  - model depth-strata vessel-bg: 0-300um=9.4967±4.1147; 300-600um=8.4736±2.9223
- `unet3d_l1_staggered`: n=70, PICP@90=0.8985, FG-PICP@90=0.6029, BG-PICP@90=0.9198, Mondrian-FG=0.8668, Mondrian-BG=0.9144, width mean/median/P90=0.0690/0.0652/0.0962, FG-ECE=0.1314, BG-ECE=0.2693
  - observed/missing PICP@90: missing=0.8647, observed=1.0000
  - dense: vessel-bg=7.5763±3.8754; vessel-pool=1.6040±0.2552
  - i0_staggered: vessel-bg=7.3399±3.2982; vessel-pool=1.6461±0.2342
  - i0_gauss: vessel-bg=8.0458±2.5781; vessel-pool=1.9356±0.2526
  - model: vessel-bg=9.3220±3.9921; vessel-pool=1.7804±0.2436
  - model depth-strata vessel-bg: 0-300um=9.4203±4.1398; 300-600um=8.3536±2.9554
