# R6 downstream analyses: TYX-S soma structure / M pre-stitch fusion / U uncertainty

Generated: 2026-12-29T16:27:43+00:00 (100% CPU).

Data: R6 `ky=4` full-video prediction cache (`r5_t0_corrected`, `r6_t1r_control`, `r6_t2r_full`, `unet3d_l1_psis_ky4`, analytic `I0_*` arms) + frozen raw-ADU reference catalogs (`catalogs/*.json`, SHA256 re-verified) + R6 unified eval JSONs.  All event scoring uses `evaluate_traces_against_frozen_catalog` (`raw_roi0`, frozen catalog).

## 1. TYX-S soma structure (`structure.csv`)

Metrics on the temporal mean projection and temporal-std activity projection of the full `[0,1600)` movie in physical ADU (`F = max(scale*mu+offset, 0)` for predictions; raw ADU for `clean_ref`), using the expert Neurofinder ROI masks:
- `soma_annulus_cnr_*`: `(mean_soma - mean_ring) / max(std_ring, 1e-6)` per ROI; the ring is distance 2-5 px outside the ROI and excludes every other ROI pixel; movie value = median over ROIs; `_retention` = median over ROIs of `pred/clean_ref` (ROIs with clean > 1e-6).
- `boundary_grad_ratio`: Sobel gradient magnitude of the mean projection at ROI boundary pixels (ROI pixels with a 4-neighbour outside); median over ROIs of `median_grad_pred / median_grad_clean`.
- `neighbor_valley_depth`: near-neighbour ROI pairs with centroid distance <= 25 px; along the centroid-to-centroid line (0.25 px bilinear sampling) `(min(peak1, peak2) - valley) / (min(peak1, peak2) - ring_bg)`; when the contrast denominator is non-finite or <= 1e-6, the depth is set to `NaN` and skipped (no epsilon-division blow-up); `neighbor_valley_ratio` = median depth (pred) / median depth (clean_ref).
- `unilateral_leakage_rate` / `unilateral_leak_dff_median`: from the R6 unified eval JSONs.

### 1.1 5-movie equal mean / 4-external mean / 4-room equal sensitivity / worst movie

**Soma-annulus CNR (mean projection)** (`soma_annulus_cnr_mean_proj`)

| method | 5-movie mean 1x | 5-movie mean 6x | 4-ext mean 1x | 4-ext mean 6x | 4-room 1x | 4-room 6x | worst 1x | worst 6x |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| clean_ref | 0.203373 | 0.203373 | -0.022874 | -0.022874 | 0.0345841 | 0.0345841 | -1.96752 (03.00) | -1.96752 (03.00) |
| I0_linear_psis | 0.194256 | 0.140815 | -0.0234874 | -0.0481162 | 0.0219228 | -0.0211663 | -1.95533 (03.00) | -1.85973 (03.00) |
| I0_psis_st | 0.194947 | 0.0959508 | -0.0291934 | -0.0704914 | 0.0240284 | -0.0588697 | -1.9587 (03.00) | -1.79698 (03.00) |
| I0_gauss_psis | 0.198509 | 0.189666 | -0.0152034 | -0.0180155 | 0.027018 | 0.024412 | -1.92653 (03.00) | -1.8761 (03.00) |
| unet3d_l1_psis_ky4 | 0.239258 | 0.0778778 | -0.00099495 | -0.0911193 | 0.0818233 | -0.0678435 | -1.82747 (03.00) | -1.78872 (03.00) |
| r5_t0_corrected | 0.139736 | 0.0191092 | -0.0804799 | -0.0699277 | -0.0185214 | -0.0962388 | -1.9085 (03.00) | -1.29203 (03.00) |
| r6_t1r_control | 0.2169 | 0.188771 | 0.00604225 | 0.00229965 | 0.0487091 | 0.0444469 | -1.85922 (03.00) | -1.60292 (03.00) |
| r6_t2r_full | 0.196572 | 0.183737 | -0.013113 | 0.032159 | 0.0350953 | 0.0503715 | -1.82128 (03.00) | -1.39713 (03.00) |

**Soma-annulus CNR retention vs clean_ref (mean projection)** (`soma_annulus_cnr_mean_proj_retention`)

| method | 5-movie mean 1x | 5-movie mean 6x | 4-ext mean 1x | 4-ext mean 6x | 4-room 1x | 4-room 6x | worst 1x | worst 6x |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| clean_ref | 1 | 1 | 1 | 1 | 1 | 1 | 1 (02.01) | 1 (02.01) |
| I0_linear_psis | 1.02519 | 0.933828 | 1.04523 | 0.973232 | 1.03195 | 0.942287 | 0.945019 (02.01) | 0.77621 (02.01) |
| I0_psis_st | 1.01677 | 0.86997 | 1.02853 | 0.916074 | 1.02201 | 0.878895 | 0.969729 (02.01) | 0.685556 (02.01) |
| I0_gauss_psis | 1.02454 | 0.98705 | 1.04772 | 1.01951 | 1.03503 | 0.996533 | 0.931827 (02.01) | 0.857222 (02.01) |
| unet3d_l1_psis_ky4 | 1.05819 | 0.89358 | 1.0608 | 0.942752 | 1.07587 | 0.910986 | 0.986543 (01.00) | 0.676516 (01.00) |
| r5_t0_corrected | 0.988428 | 0.728058 | 0.980498 | 0.819998 | 1.0039 | 0.752364 | 0.913491 (04.00) | 0.360295 (02.01) |
| r6_t1r_control | 1.05078 | 0.991926 | 1.05874 | 1.04005 | 1.0584 | 1.01489 | 1.00203 (04.00) | 0.799447 (02.01) |
| r6_t2r_full | 1.02595 | 0.992235 | 1.05074 | 1.06805 | 1.04543 | 1.04441 | 0.926775 (02.01) | 0.688992 (02.01) |

**Soma-annulus CNR (activity/std projection)** (`soma_annulus_cnr_act_proj`)

| method | 5-movie mean 1x | 5-movie mean 6x | 4-ext mean 1x | 4-ext mean 6x | 4-room 1x | 4-room 6x | worst 1x | worst 6x |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| clean_ref | 0.140691 | 0.140691 | -0.116956 | -0.116956 | -0.0440662 | -0.0440662 | -2.48029 (03.00) | -2.48029 (03.00) |
| I0_linear_psis | 0.210238 | 0.0879886 | -0.0459795 | -0.0895148 | 0.0328755 | -0.0736074 | -2.30342 (03.00) | -1.98743 (03.00) |
| I0_psis_st | 0.221948 | 0.0403184 | -0.0226805 | -0.115207 | 0.0526174 | -0.10451 | -2.15653 (03.00) | -1.85122 (03.00) |
| I0_gauss_psis | 0.500635 | 0.213901 | 0.213811 | -0.00118075 | 0.352715 | 0.0519979 | -1.61495 (03.00) | -2.01128 (03.00) |
| unet3d_l1_psis_ky4 | 0.293605 | 0.0361154 | 0.068989 | -0.0976047 | 0.123762 | -0.0946861 | -1.95283 (03.00) | -1.6804 (03.00) |
| r5_t0_corrected | 0.253973 | 0.168702 | 0.0198382 | 0.016563 | 0.104158 | 0.0675521 | -1.85772 (03.00) | -1.23323 (03.00) |
| r6_t1r_control | 0.286842 | 0.195877 | 0.0406355 | -0.0030405 | 0.124568 | 0.065483 | -1.91993 (03.00) | -1.59482 (03.00) |
| r6_t2r_full | 0.331927 | 0.245004 | 0.0747537 | 0.053395 | 0.187142 | 0.127228 | -1.78864 (03.00) | -1.39506 (03.00) |

**Soma-annulus CNR retention vs clean_ref (activity projection)** (`soma_annulus_cnr_act_proj_retention`)

| method | 5-movie mean 1x | 5-movie mean 6x | 4-ext mean 1x | 4-ext mean 6x | 4-room 1x | 4-room 6x | worst 1x | worst 6x |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| clean_ref | 1 | 1 | 1 | 1 | 1 | 1 | 1 (02.01) | 1 (02.01) |
| I0_linear_psis | 1.05846 | 0.495655 | 1.06941 | 0.455084 | 1.06291 | 0.418152 | 1.0147 (02.01) | -0.441397 (03.00) |
| I0_psis_st | 1.06926 | 0.434464 | 1.07381 | 0.407717 | 1.08242 | 0.370265 | 0.967937 (01.00) | -0.398635 (03.00) |
| I0_gauss_psis | 1.36084 | 0.831634 | 1.37208 | 0.824029 | 1.40089 | 0.80048 | 1.12767 (01.00) | 0.225579 (03.00) |
| unet3d_l1_psis_ky4 | 1.15651 | 0.398358 | 1.17044 | 0.378655 | 1.16718 | 0.340114 | 1.03546 (01.00) | -0.44868 (03.00) |
| r5_t0_corrected | 1.00681 | 0.497067 | 0.993569 | 0.446109 | 1.00651 | 0.44956 | 0.895901 (03.00) | -0.158568 (03.00) |
| r6_t1r_control | 1.11298 | 0.659478 | 1.1113 | 0.604164 | 1.1236 | 0.623653 | 1.04322 (01.00) | 0.193234 (03.00) |
| r6_t2r_full | 1.0407 | 0.681806 | 1.01182 | 0.642148 | 1.03667 | 0.650369 | 0.753779 (03.00) | 0.268883 (03.00) |

**Boundary Sobel-gradient retention ratio** (`boundary_grad_ratio`)

| method | 5-movie mean 1x | 5-movie mean 6x | 4-ext mean 1x | 4-ext mean 6x | 4-room 1x | 4-room 6x | worst 1x | worst 6x |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| clean_ref | 1 | 1 | 1 | 1 | 1 | 1 | 1 (02.01) | 1 (02.01) |
| I0_linear_psis | 0.760648 | 0.849468 | 0.773411 | 0.8368 | 0.755508 | 0.82563 | 0.709596 (02.01) | 0.699707 (03.00) |
| I0_psis_st | 0.884011 | 1.0646 | 0.891631 | 1.02657 | 0.877269 | 1.03072 | 0.843193 (04.00) | 0.808299 (03.00) |
| I0_gauss_psis | 0.672497 | 0.716539 | 0.692609 | 0.724185 | 0.663223 | 0.700981 | 0.592049 (02.01) | 0.63647 (04.00) |
| unet3d_l1_psis_ky4 | 0.69274 | 0.555731 | 0.719049 | 0.576824 | 0.682288 | 0.570982 | 0.587506 (02.01) | 0.471362 (02.01) |
| r5_t0_corrected | 0.562273 | 0.323922 | 0.583366 | 0.367115 | 0.564917 | 0.317836 | 0.477902 (02.01) | 0.151153 (02.01) |
| r6_t1r_control | 0.695115 | 0.4973 | 0.713313 | 0.539007 | 0.694555 | 0.493579 | 0.622324 (02.01) | 0.330473 (02.01) |
| r6_t2r_full | 0.596051 | 0.413242 | 0.622641 | 0.43243 | 0.596574 | 0.407748 | 0.489693 (02.01) | 0.336487 (02.01) |

**Near-neighbour line-profile valley depth (mean projection)** (`neighbor_valley_depth`)

| method | 5-movie mean 1x | 5-movie mean 6x | 4-ext mean 1x | 4-ext mean 6x | 4-room 1x | 4-room 6x | worst 1x | worst 6x |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| clean_ref | 0.62684 | 0.62684 | 0.507603 | 0.507603 | 0.627335 | 0.627335 | -0.481114 (03.00) | -0.481114 (03.00) |
| I0_linear_psis | 0.351135 | 0.584481 | 0.203463 | 0.435357 | 0.382089 | 0.585602 | -0.665985 (03.00) | -0.486008 (03.00) |
| I0_psis_st | 0.566356 | 0.782692 | 0.439497 | 0.63201 | 0.578576 | 0.768795 | -0.488654 (03.00) | -0.386102 (03.00) |
| I0_gauss_psis | 0.292336 | 0.374108 | 0.136471 | 0.205579 | 0.338969 | 0.407985 | -0.563267 (03.00) | -0.517538 (03.00) |
| unet3d_l1_psis_ky4 | 0.346622 | 0.740853 | 0.219248 | 0.571446 | 0.38355 | 0.709267 | -0.603161 (03.00) | -0.481165 (03.00) |
| r5_t0_corrected | 0.452858 | 0.432091 | 0.316592 | 0.325691 | 0.482656 | 0.482651 | -0.45763 (03.00) | -0.344549 (03.00) |
| r6_t1r_control | 0.410646 | 0.410427 | 0.278643 | 0.274804 | 0.438559 | 0.440928 | -0.50989 (03.00) | -0.51784 (03.00) |
| r6_t2r_full | 0.331928 | 0.323308 | 0.215134 | 0.162634 | 0.372906 | 0.394688 | -0.580744 (03.00) | -0.338352 (03.00) |

**Near-neighbour valley-depth ratio vs clean_ref** (`neighbor_valley_ratio`)

| method | 5-movie mean 1x | 5-movie mean 6x | 4-ext mean 1x | 4-ext mean 6x | 4-room 1x | 4-room 6x | worst 1x | worst 6x |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| clean_ref | 1 | 1 | 1 | 1 | 1 | 1 | 1 (02.01) | 1 (02.01) |
| I0_linear_psis | 0.758362 | 0.964395 | 0.734636 | 0.938011 | 0.855228 | 0.968505 | 0.274049 (01.01) | 0.678811 (01.01) |
| I0_psis_st | 0.922076 | 1.14894 | 0.90939 | 1.12239 | 0.944894 | 1.0979 | 0.794571 (01.01) | 0.802516 (03.00) |
| I0_gauss_psis | 0.61402 | 0.699296 | 0.560104 | 0.636706 | 0.722732 | 0.775691 | 0.0449737 (01.01) | 0.231847 (01.01) |
| unet3d_l1_psis_ky4 | 0.707139 | 1.18517 | 0.69002 | 1.16019 | 0.802844 | 1.12867 | 0.24269 (01.01) | 0.81832 (04.00) |
| r5_t0_corrected | 0.754922 | 0.6279 | 0.717631 | 0.590614 | 0.808415 | 0.696736 | 0.445961 (01.01) | 0.144247 (01.00) |
| r6_t1r_control | 0.737838 | 0.730376 | 0.709698 | 0.697141 | 0.801612 | 0.801989 | 0.424874 (01.01) | 0.203407 (01.00) |
| r6_t2r_full | 0.670682 | 0.485684 | 0.657361 | 0.388312 | 0.770048 | 0.591334 | 0.214137 (01.01) | 0.0275496 (01.01) |

**Unified-eval unilateral near-neighbour crosstalk leakage rate** (`unilateral_leakage_rate`)

| method | 5-movie mean 1x | 5-movie mean 6x | 4-ext mean 1x | 4-ext mean 6x | 4-room 1x | 4-room 6x | worst 1x | worst 6x |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| clean_ref |  |  |  |  |  |  |  |  |
| I0_linear_psis | 0.139438 | 0.191723 | 0.141184 | 0.136412 | 0.11872 | 0.186427 | 0.270073 (01.01) | 0.412968 (02.01) |
| I0_psis_st | 0.0913374 | 0.15694 | 0.0974416 | 0.123967 | 0.0770408 | 0.146675 | 0.175182 (01.01) | 0.288835 (02.01) |
| I0_gauss_psis | 0.0706954 | 0.108645 | 0.074413 | 0.0960178 | 0.0617711 | 0.098044 | 0.125194 (01.01) | 0.16722 (01.01) |
| unet3d_l1_psis_ky4 | 0.0679214 | 0.323103 | 0.0644441 | 0.22288 | 0.0633189 | 0.305014 | 0.097766 (01.01) | 0.723994 (02.01) |
| r5_t0_corrected | 0.102033 | 0.139291 | 0.101622 | 0.138919 | 0.0910676 | 0.125023 | 0.173413 (01.01) | 0.244194 (01.01) |
| r6_t1r_control | 0.074422 | 0.0957346 | 0.0775109 | 0.0990372 | 0.0629733 | 0.0811524 | 0.124088 (01.00) | 0.189117 (01.01) |
| r6_t2r_full | 0.101697 | 0.119552 | 0.110132 | 0.123954 | 0.0867558 | 0.102469 | 0.179164 (01.01) | 0.238664 (01.01) |

### 1.2 Per-movie detail (6x, mean-projection CNR, boundary gradient ratio, valley depth)

| movie | method | cnr_mean_proj | cnr_ret | cnr_act_proj | cnr_act_ret | boundary_grad_ratio | valley_depth | valley_ratio | unilateral_leakage_rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| neurofinder.02.01 | clean_ref | 1.10836 | 1 | 1.17128 | 1 | 1 | 1.10379 | 1 |  |
| neurofinder.02.01 | I0_linear_psis | 0.896538 | 0.77621 | 0.798002 | 0.657937 | 0.900137 | 1.18098 | 1.06993 | 0.412968 |
| neurofinder.02.01 | I0_psis_st | 0.76172 | 0.685556 | 0.66242 | 0.541452 | 1.21671 | 1.38542 | 1.25515 | 0.288835 |
| neurofinder.02.01 | I0_gauss_psis | 1.02039 | 0.857222 | 1.07423 | 0.86205 | 0.685955 | 1.04822 | 0.949657 | 0.159154 |
| neurofinder.02.01 | unet3d_l1_psis_ky4 | 0.753866 | 0.696892 | 0.570996 | 0.477171 | 0.471362 | 1.41848 | 1.2851 | 0.723994 |
| neurofinder.02.01 | r5_t0_corrected | 0.375257 | 0.360295 | 0.777257 | 0.700897 | 0.151153 | 0.857693 | 0.777045 | 0.140777 |
| neurofinder.02.01 | r6_t1r_control | 0.934654 | 0.799447 | 0.991549 | 0.880734 | 0.330473 | 0.952917 | 0.863315 | 0.0825243 |
| neurofinder.02.01 | r6_t2r_full | 0.790047 | 0.688992 | 1.01144 | 0.840438 | 0.336487 | 0.966003 | 0.875171 | 0.101942 |
| neurofinder.01.00 | clean_ref | 1.04642 | 1 | 0.987828 | 1 | 1 | 0.579001 | 1 |  |
| neurofinder.01.00 | I0_linear_psis | 0.904958 | 0.83972 | 0.800319 | 0.787042 | 1.03699 | 0.7047 | 1.2171 | 0.189146 |
| neurofinder.01.00 | I0_psis_st | 0.760254 | 0.74259 | 0.616598 | 0.622638 | 1.38862 | 0.874779 | 1.51084 | 0.178356 |
| neurofinder.01.00 | I0_gauss_psis | 1.00777 | 0.921118 | 0.917516 | 0.895749 | 0.835301 | 0.321688 | 0.555591 | 0.134878 |
| neurofinder.01.00 | unet3d_l1_psis_ky4 | 0.68237 | 0.676516 | 0.542821 | 0.550817 | 0.508932 | 1.00114 | 1.72909 | 0.534116 |
| neurofinder.01.00 | r5_t0_corrected | 0.467645 | 0.492318 | 0.630088 | 0.719988 | 0.262518 | 0.0835194 | 0.144247 | 0.148524 |
| neurofinder.01.00 | r6_t1r_control | 0.876791 | 0.836994 | 0.815962 | 0.843139 | 0.431558 | 0.117773 | 0.203407 | 0.11901 |
| neurofinder.01.00 | r6_t2r_full | 0.814249 | 0.72024 | 0.794125 | 0.827145 | 0.408117 | 0.0570989 | 0.0986163 | 0.137099 |
| neurofinder.01.01 | clean_ref | 0.710635 | 1 | 0.771614 | 1 | 1 | 0.670724 | 1 |  |
| neurofinder.01.01 | I0_linear_psis | 0.672519 | 0.960259 | 0.668426 | 0.824294 | 0.852643 | 0.455295 | 0.678811 | 0.236673 |
| neurofinder.01.01 | I0_psis_st | 0.670212 | 0.925958 | 0.622665 | 0.759878 | 1.01161 | 0.801783 | 1.1954 | 0.217651 |
| neurofinder.01.01 | I0_gauss_psis | 0.69359 | 0.97712 | 0.805515 | 1.01675 | 0.722241 | 0.155505 | 0.231847 | 0.16722 |
| neurofinder.01.01 | unet3d_l1_psis_ky4 | 0.639156 | 0.971404 | 0.575822 | 0.711847 | 0.480529 | 0.733248 | 1.09322 | 0.256802 |
| neurofinder.01.01 | r5_t0_corrected | 0.493358 | 0.76935 | 0.516513 | 0.6542 | 0.434021 | 0.376183 | 0.560861 | 0.244194 |
| neurofinder.01.01 | r6_t1r_control | 0.655339 | 0.963108 | 0.618948 | 0.762424 | 0.59281 | 0.459073 | 0.684444 | 0.189117 |
| neurofinder.01.01 | r6_t2r_full | 0.620145 | 0.846826 | 0.638087 | 0.787965 | 0.462318 | 0.0184782 | 0.0275496 | 0.238664 |
| neurofinder.03.00 | clean_ref | -1.96752 | 1 | -2.48029 | 1 | 1 | -0.481114 | 1 |  |
| neurofinder.03.00 | I0_linear_psis | -1.85973 | 1.07311 | -1.98743 | -0.441397 | 0.699707 | -0.486008 | 1.01017 | 0.0273667 |
| neurofinder.03.00 | I0_psis_st | -1.79698 | 0.994528 | -1.85122 | -0.398635 | 0.808299 | -0.386102 | 0.802516 | 0.0237364 |
| neurofinder.03.00 | I0_gauss_psis | -1.8761 | 1.14154 | -2.01128 | 0.225579 | 0.702728 | -0.517538 | 1.07571 | 0.0177325 |
| neurofinder.03.00 | unet3d_l1_psis_ky4 | -1.78872 | 1.15394 | -1.6804 | -0.44868 | 0.677795 | -0.481165 | 1.00011 | 0.0237364 |
| neurofinder.03.00 | r5_t0_corrected | -1.29203 | 1.13764 | -1.23323 | -0.158568 | 0.26497 | -0.344549 | 0.716148 | 0.0474728 |
| neurofinder.03.00 | r6_t1r_control | -1.60292 | 1.3792 | -1.59482 | 0.193234 | 0.458478 | -0.51784 | 1.07633 | 0.0230383 |
| neurofinder.03.00 | r6_t2r_full | -1.39713 | 1.78231 | -1.39506 | 0.268883 | 0.368214 | -0.338352 | 0.703268 | 0.024993 |
| neurofinder.04.00 | clean_ref | 0.118969 | 1 | 0.253024 | 1 | 1 | 1.2618 | 1 |  |
| neurofinder.04.00 | I0_linear_psis | 0.0897882 | 1.01984 | 0.160626 | 0.650398 | 0.757861 | 1.06744 | 0.845964 | 0.0924619 |
| neurofinder.04.00 | I0_psis_st | 0.0845482 | 1.00122 | 0.151129 | 0.646985 | 0.89776 | 1.23758 | 0.980805 | 0.0761233 |
| neurofinder.04.00 | I0_gauss_psis | 0.102678 | 1.03825 | 0.283526 | 1.15804 | 0.63647 | 0.862663 | 0.683676 | 0.0642406 |
| neurofinder.04.00 | unet3d_l1_psis_ky4 | 0.102717 | 0.96915 | 0.171338 | 0.700634 | 0.640039 | 1.03256 | 0.81832 | 0.0768659 |
| neurofinder.04.00 | r5_t0_corrected | 0.0513162 | 0.880686 | 0.152881 | 0.568816 | 0.50695 | 1.18761 | 0.941198 | 0.115485 |
| neurofinder.04.00 | r6_t1r_control | 0.0799886 | 0.980881 | 0.147748 | 0.617861 | 0.673182 | 1.04021 | 0.824384 | 0.0649833 |
| neurofinder.04.00 | r6_t2r_full | 0.091372 | 0.922808 | 0.176428 | 0.684599 | 0.491072 | 0.913311 | 0.723815 | 0.0950613 |

## 2. M pre-stitch 4-way fusion (`fusion.csv`)

`r5_t0_corrected` and `r6_t2r_full` both carry the `--save-fusion-modes` single-forward volumes (`fusion_none_norm`, `fusion_hard_norm`, `fusion_fixed_norm`, `fusion_soft_norm`; fixed blend weight 0.5).  Each volume was scored with the SAME `evaluate_traces_against_frozen_catalog` (`raw_roi0`, frozen raw-ADU catalog) as the main R6 tables.

### 2.1 5-movie equal mean per arm x fusion mode

| arm | mode | event_f1 1x | event_f1 6x | precision 6x | recall 6x | fp/min/cell 6x | ADU rel med % 6x | dF/F rel med % 6x | FROC r1.5 6x | FROC r2.0 6x | FROC r3.0 6x | dF1 vs none 6x | dFP vs none 6x |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r5_t0_corrected | none | 0.516234 | 0.351861 | 0.427317 | 0.31393 | 1.98534 | -72.0842 | -68.0356 | 0.27314 | 0.310551 | 0.36817 | 0 | 0 |
| r5_t0_corrected | hard | 0.5206 | 0.36145 | 0.343809 | 0.434994 | 5.47543 | -60.7237 | -50.7298 | 0.290712 | 0.326084 | 0.378009 | 0.00958858 | 3.4901 |
| r5_t0_corrected | fixed | 0.52047 | 0.376709 | 0.372042 | 0.406792 | 3.77533 | -65.9351 | -59.6675 | 0.276582 | 0.313331 | 0.376251 | 0.0248482 | 1.78998 |
| r5_t0_corrected | soft | 0.517689 | 0.368979 | 0.416977 | 0.340822 | 2.23058 | -70.8231 | -66.3717 | 0.281811 | 0.320766 | 0.380376 | 0.0171179 | 0.245234 |
| r6_t2r_full | none | 0.52015 | 0.353887 | 0.405453 | 0.325961 | 2.19256 | -75.5264 | -72.5025 | 0.272483 | 0.306811 | 0.363822 | 0 | 0 |
| r6_t2r_full | hard | 0.523864 | 0.349449 | 0.325789 | 0.42875 | 5.50686 | -64.6662 | -56.0387 | 0.277236 | 0.310046 | 0.360911 | -0.00443846 | 3.3143 |
| r6_t2r_full | fixed | 0.524873 | 0.367804 | 0.354285 | 0.407487 | 3.91055 | -69.6468 | -64.6574 | 0.268054 | 0.30449 | 0.370063 | 0.0139175 | 1.71799 |
| r6_t2r_full | soft | 0.522294 | 0.363494 | 0.396759 | 0.345182 | 2.39706 | -74.5575 | -70.9401 | 0.275431 | 0.313923 | 0.372228 | 0.00960742 | 0.204498 |

### 2.2 Sensitivity (event_f1: 4-external mean / 4-room equal / worst movie)

| arm | mode | 5-movie 1x | 4-ext 1x | 4-room 1x | worst 1x | 5-movie 6x | 4-ext 6x | 4-room 6x | worst 6x |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| r5_t0_corrected | none | 0.516234 | 0.521468 | 0.519138 | 0.440003 (03.00) | 0.351861 | 0.35812 | 0.347232 | 0.231312 (03.00) |
| r5_t0_corrected | hard | 0.5206 | 0.521937 | 0.525363 | 0.454927 (03.00) | 0.36145 | 0.385328 | 0.348445 | 0.256907 (03.00) |
| r5_t0_corrected | fixed | 0.52047 | 0.523358 | 0.524401 | 0.44859 (03.00) | 0.376709 | 0.390363 | 0.366673 | 0.266383 (03.00) |
| r5_t0_corrected | soft | 0.517689 | 0.521965 | 0.521039 | 0.443823 (03.00) | 0.368979 | 0.37508 | 0.362554 | 0.250263 (03.00) |
| r6_t2r_full | none | 0.52015 | 0.526628 | 0.522081 | 0.45347 (03.00) | 0.353887 | 0.357613 | 0.34494 | 0.21237 (03.00) |
| r6_t2r_full | hard | 0.523864 | 0.527257 | 0.527217 | 0.468717 (03.00) | 0.349449 | 0.368205 | 0.336708 | 0.239756 (03.00) |
| r6_t2r_full | fixed | 0.524873 | 0.529122 | 0.527276 | 0.46137 (03.00) | 0.367804 | 0.377527 | 0.356687 | 0.248503 (03.00) |
| r6_t2r_full | soft | 0.522294 | 0.527847 | 0.524555 | 0.461046 (03.00) | 0.363494 | 0.368106 | 0.353568 | 0.225338 (03.00) |

### 2.3 Pre-stitch / tile-seam verification

Tile grid: `tile_xy=128`, `overlap_xy=16` (`inference_protocol` in the R6 eval JSON).  `seam_grad_ratio` = mean spatial step at tile-boundary rows/cols divided by the interior median step on the temporal mean projection (1.0 = no seam discontinuity).  `max_abs_diff_vs_mu` compares each fusion volume with the stored default `mu` (for `r6_t2r_full` / `r5_t0_corrected` the default output IS soft fusion, so `soft` must be 0.0).

| arm | factor | mode | seam_grad_ratio (max over movies) | seam_grad_ratio (5-movie mean) | max_abs_diff_vs_mu (5-movie mean) | event_f1 - eval_json (max abs) | all_finite |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| r5_t0_corrected | 1x | none | 2.10115 | 1.5027 | 0.774902 | 0.0052858 | True |
| r5_t0_corrected | 1x | hard | 1.96075 | 1.4337 | 1.00825 | 0.0146682 | True |
| r5_t0_corrected | 1x | fixed | 2.02102 | 1.45934 | 0.48501 | 0.0083332 | True |
| r5_t0_corrected | 1x | soft | 1.99563 | 1.46333 | 0 | 0.000357357 | True |
| r5_t0_corrected | 6x | none | 4.55322 | 2.52564 | 0.603832 | 0.0452318 | True |
| r5_t0_corrected | 6x | hard | 1.81203 | 1.3555 | 2.22969 | 0.0788906 | True |
| r5_t0_corrected | 6x | fixed | 2.13479 | 1.60101 | 1.0084 | 0.0420142 | True |
| r5_t0_corrected | 6x | soft | 4.23073 | 2.34895 | 0 | 0.000615461 | True |
| r6_t2r_full | 1x | none | 2.46789 | 1.71517 | 1.08752 | 0.00756605 | True |
| r6_t2r_full | 1x | hard | 1.89543 | 1.43835 | 0.884571 | 0.0102108 | True |
| r6_t2r_full | 1x | fixed | 2.12386 | 1.54691 | 0.607495 | 0.0077968 | True |
| r6_t2r_full | 1x | soft | 1.95355 | 1.50619 | 0 | 0.000398332 | True |
| r6_t2r_full | 6x | none | 2.18675 | 1.82619 | 0.853051 | 0.0184381 | True |
| r6_t2r_full | 6x | hard | 1.75249 | 1.37005 | 2.19976 | 0.0706762 | True |
| r6_t2r_full | 6x | fixed | 1.94935 | 1.55281 | 1.06719 | 0.0231647 | True |
| r6_t2r_full | 6x | soft | 2.16868 | 1.80462 | 0 | 0.000103346 | True |

**Honest seam conclusion**: pre-stitch fusion eliminates cross-mode stitching-order differences (`max|soft − stored_mu| = 0.0` for `soft`, 5-movie mean), but it does NOT remove residual tile-boundary gradients.  On 6x `soft`, the residual `seam_grad_ratio` is still `1.47396–2.16868` (5-movie mean `1.80462`) for `r6_t2r_full` and `1.33115–4.23073` (5-movie mean `2.34895`) for `r5_t0_corrected` (`02.01` reaches `4.23073` vs clean_ref `1.14192`).  These residual tile seams are honestly reported as a remaining limitation; no seam-free claim is made.

## 3. U uncertainty calibration and event-level risk ranking (`uncertainty.csv`)

### 3.1 Intensity-level 90% interval coverage and width — TRUE `raw_roi0` recalibration

Main table = true `raw_roi0` physical-domain recalibration: `F_pix = scale*mu + offset` (no `dark_b0`), unbiased signed ROI mean -> ROI-trace non-negative clamp -> per-ROI P20 F0 + shared frozen `f0_floor`; ROI `sigma_dff = sqrt(mean_ROI(var)*scale^2) / max(F0_pred, f0_floor)`; the 90% split-conformal multiplier `q90_raw_roi0` is fitted ONLY on 00.08 calib `[1700,3336)` in the same `raw_roi0` domain. Coverage/width are reported per movie and as 5-movie equal means; widths are in physical dF/F units.

| arm | factor | q90_raw_roi0 | 5-movie PICP90 | 5-movie half-width med | 5-movie half-width p90 | 5-movie active-peak cov | 5-movie all-ref-peak cov | 5-movie quiet cov | worst PICP90 movie |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| r5_t0_corrected | 1x | 0.226249 | 0.896346 | 0.256398 | 0.437563 | 0.416522 | 0.491922 | 0.904431 | 0.785696 (03.00) |
| r5_t0_corrected | 6x | 0.212039 | 0.870728 | 0.336532 | 0.535042 | 0.402341 | 0.467585 | 0.881294 | 0.76468 (02.01) |
| r6_t1r_control | 1x | 0.221333 | 0.864001 | 0.255555 | 0.640388 | 0.431444 | 0.501208 | 0.873488 | 0.734078 (03.00) |
| r6_t1r_control | 6x | 0.17799 | 0.816275 | 0.301035 | 0.618843 | 0.311196 | 0.422323 | 0.825839 | 0.751681 (03.00) |
| r6_t2r_full | 1x | 0.239197 | 0.915892 | 0.261935 | 0.514986 | 0.476177 | 0.547893 | 0.922884 | 0.806838 (03.00) |
| r6_t2r_full | 6x | 0.215368 | 0.883892 | 0.333097 | 0.597979 | 0.38409 | 0.487996 | 0.891804 | 0.802921 (02.01) |
| unet3d_l1_psis_ky4 | 1x | 0.21819 | 0.82726 | 0.330622 | 0.993173 | 0.395664 | 0.506159 | 0.839475 | 0.629512 (02.01) |
| unet3d_l1_psis_ky4 | 6x | 0.0715172 | 0.651855 | 2.6539 | 3.22677 | 0.28762 | 0.406626 | 0.663862 | 0.452263 (04.00) |

#### Legacy old-domain sensitivity (eval JSON `roi_picp90` — NOT mixed with the main table)

The R6 eval JSON ROI interval used the legacy dark_b0-subtracted per-pixel-clamp domain (`_extract_physical_roi_traces`) and is shown ONLY as a sensitivity comparison; the main table above is the true `raw_roi0` recalibration.

| arm | factor | legacy 5-movie PICP90 | legacy 5-movie half-width med | legacy 5-movie active-peak cov | ΔPICP90 (raw_roi0 − legacy) |
| --- | ---: | ---: | ---: | ---: | ---: |
| r5_t0_corrected | 1x | 0.896834 | 0.257163 | 0.419341 | -0.0005 |
| r5_t0_corrected | 6x | 0.870969 | 0.337132 | 0.40154 | -0.0002 |
| r6_t1r_control | 1x | 0.864618 | 0.25672 | 0.438776 | -0.0006 |
| r6_t1r_control | 6x | 0.816947 | 0.301864 | 0.309222 | -0.0007 |
| r6_t2r_full | 1x | 0.916149 | 0.26365 | 0.480418 | -0.0003 |
| r6_t2r_full | 6x | 0.884119 | 0.333664 | 0.382414 | -0.0002 |
| unet3d_l1_psis_ky4 | 1x | 0.827934 | 0.331552 | 0.395652 | -0.0007 |
| unet3d_l1_psis_ky4 | 6x | 0.824879 | 3.75273 | 0.477233 | -0.1730 |

#### Conformal multiplier fitted on 00.08 calib `[1700,3336)` in true `raw_roi0`

| arm | factor | q90_raw_roi0 | n_calib | f0_floor |
| --- | ---: | ---: | ---: | ---: |
| r5_t0_corrected | 1x | 0.226249 | 752560 | 3.09599 |
| r5_t0_corrected | 6x | 0.212039 | 752560 | 3.09599 |
| r6_t1r_control | 1x | 0.221333 | 752560 | 3.09599 |
| r6_t1r_control | 6x | 0.17799 | 752560 | 3.09599 |
| r6_t2r_full | 1x | 0.239197 | 752560 | 3.09599 |
| r6_t2r_full | 6x | 0.215368 | 752560 | 3.09599 |
| unet3d_l1_psis_ky4 | 1x | 0.21819 | 752560 | 3.09599 |
| unet3d_l1_psis_ky4 | 6x | 0.0715172 | 752560 | 3.09599 |

### 3.2 Event-level risk ranking (parameters fitted ONLY on 00.08 calib [1700,3336))

Labels: `fp` = predicted event not matched to the frozen reference catalog (all predicted events); `amp_large_err` = matched predicted event with `|pred-ref|/|ref| > 50%` (matched events only).  Risk scores (higher = riskier): `sigma_dff` (mean predicted waveform std in ±2 frames around the predicted peak), `rel_unc = sigma_dff / |peak_amp_dFF|`, `calibrated_fp` / `calibrated_amp` (L2 logistic on log sigma_dff, log rel_unc, log sigma_adu; features deployment-only, fitted on 00.08 calib only), baselines `peak_height` (-peak amp), `brightness` (-F0), `random`.  AUROC 0.5 = random ranking.

| arm | score | target | pooled 5-movie AUROC 1x | pooled 5-movie AUROC 6x | pooled Spearman 1x | pooled Spearman 6x | top20/bottom20 err ratio 1x | top20/bottom20 err ratio 6x | per-movie AUROC mean (min-max) 6x |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| r5_t0_corrected | sigma_dff | fp | 0.505504 | 0.46892 | 0.00944694 | -0.0531999 | 1.06109 | 0.853786 | 0.427283 (0.374118-0.472709) |
| r5_t0_corrected | sigma_dff | amp_large_err | 0.49043 | 0.598247 | -0.0612029 | 0.25719 | 0.919024 | 1.34165 | 0.531757 (0.430702-0.642824) |
| r5_t0_corrected | rel_unc | fp | 0.591327 | 0.522925 | 0.156762 | 0.0392401 | 2.0028 | 1.18058 | 0.54476 (0.468987-0.654208) |
| r5_t0_corrected | rel_unc | amp_large_err | 0.702266 | 0.639328 | 0.312258 | 0.255216 | 4.14249 | 2.10739 | 0.617003 (0.445425-0.717307) |
| r5_t0_corrected | calibrated_fp | fp | 0.539013 | 0.500956 | 0.0669651 | 0.00163621 | 1.37654 | 0.983099 | 0.524652 (0.449953-0.623766) |
| r5_t0_corrected | calibrated_fp | amp_large_err | 0.595231 | 0.600894 | 0.128385 | 0.240323 | 1.62108 | 1.44192 | 0.622505 (0.531804-0.689382) |
| r5_t0_corrected | calibrated_amp | fp | 0.586606 | 0.527812 | 0.148658 | 0.0476065 | 1.91247 | 1.1724 | 0.54889 (0.473766-0.65779) |
| r5_t0_corrected | calibrated_amp | amp_large_err | 0.692936 | 0.617197 | 0.303656 | 0.214947 | 3.77857 | 1.82481 | 0.612274 (0.427941-0.715251) |
| r5_t0_corrected | peak_height | fp | 0.570248 | 0.547021 | 0.12058 | 0.0804857 | 1.3858 | 1.17176 | 0.559295 (0.497619-0.646571) |
| r5_t0_corrected | peak_height | amp_large_err | 0.693231 | 0.54849 | 0.329171 | 0.029425 | 3.13183 | 1.33699 | 0.592666 (0.373483-0.672311) |
| r5_t0_corrected | brightness | fp | 0.499543 | 0.496789 | -0.000784324 | -0.00549577 | 1.16038 | 0.999232 | 0.503204 (0.473838-0.540697) |
| r5_t0_corrected | brightness | amp_large_err | 0.451591 | 0.458799 | -0.0950931 | -0.00660832 | 0.79664 | 0.866113 | 0.505388 (0.450001-0.538753) |
| r5_t0_corrected | random | fp | 0.499028 | 0.504059 | -0.00166822 | 0.00694716 | 1.01323 | 1.02129 | 0.494416 (0.472009-0.515522) |
| r5_t0_corrected | random | amp_large_err | 0.497191 | 0.500052 | -0.00235225 | 0.00182369 | 0.968146 | 0.979894 | 0.504675 (0.491195-0.516771) |
| r6_t1r_control | sigma_dff | fp | 0.495511 | 0.431257 | -0.00766495 | -0.117284 | 0.911548 | 0.74617 | 0.430021 (0.38098-0.489166) |
| r6_t1r_control | sigma_dff | amp_large_err | 0.5016 | 0.528754 | -0.00502268 | 0.152824 | 1.07218 | 1.07269 | 0.518273 (0.463578-0.566943) |
| r6_t1r_control | rel_unc | fp | 0.555189 | 0.532265 | 0.0942381 | 0.0550477 | 1.49383 | 1.17282 | 0.553803 (0.494388-0.6469) |
| r6_t1r_control | rel_unc | amp_large_err | 0.667721 | 0.610584 | 0.285612 | 0.188297 | 2.67115 | 1.65079 | 0.605977 (0.465802-0.749226) |
| r6_t1r_control | calibrated_fp | fp | 0.534081 | 0.477144 | 0.0581949 | -0.0389955 | 1.19956 | 0.97427 | 0.519889 (0.447141-0.615514) |
| r6_t1r_control | calibrated_fp | amp_large_err | 0.620426 | 0.599602 | 0.203013 | 0.231972 | 2.21107 | 1.54341 | 0.608327 (0.523882-0.710663) |
| r6_t1r_control | calibrated_amp | fp | 0.538057 | 0.523178 | 0.0649848 | 0.0395442 | 1.27676 | 1.05486 | 0.508461 (0.444192-0.614327) |
| r6_t1r_control | calibrated_amp | amp_large_err | 0.542522 | 0.629574 | 0.0749637 | 0.175021 | 1.14656 | 2.24401 | 0.595954 (0.475541-0.735914) |
| r6_t1r_control | peak_height | fp | 0.560791 | 0.579823 | 0.103804 | 0.136187 | 1.43006 | 1.31377 | 0.58328 (0.531255-0.651948) |
| r6_t1r_control | peak_height | amp_large_err | 0.65441 | 0.579201 | 0.259414 | 0.0542201 | 2.34823 | 1.4396 | 0.588851 (0.425497-0.738172) |
| r6_t1r_control | brightness | fp | 0.495567 | 0.455288 | -0.00756951 | -0.0762836 | 1.19574 | 0.873611 | 0.494738 (0.427884-0.581743) |
| r6_t1r_control | brightness | amp_large_err | 0.558688 | 0.420545 | 0.0863263 | -0.0436433 | 1.27389 | 0.724138 | 0.528041 (0.492751-0.567284) |
| r6_t1r_control | random | fp | 0.499567 | 0.506555 | -0.000739194 | 0.0111837 | 1.00197 | 1.02082 | 0.50184 (0.494906-0.51255) |
| r6_t1r_control | random | amp_large_err | 0.497013 | 0.501884 | -0.00138407 | 0.00561522 | 0.974186 | 1.01299 | 0.508453 (0.480127-0.52913) |
| r6_t2r_full | sigma_dff | fp | 0.466751 | 0.45886 | -0.0573298 | -0.070035 | 0.816782 | 0.857092 | 0.448174 (0.381408-0.484303) |
| r6_t2r_full | sigma_dff | amp_large_err | 0.493478 | 0.533103 | -0.0300652 | 0.125642 | 0.922383 | 1.12141 | 0.511481 (0.44499-0.565779) |
| r6_t2r_full | rel_unc | fp | 0.588079 | 0.524556 | 0.151872 | 0.0418036 | 1.9688 | 1.16339 | 0.559493 (0.479583-0.662666) |
| r6_t2r_full | rel_unc | amp_large_err | 0.689237 | 0.6212 | 0.321725 | 0.215348 | 3.88406 | 1.90348 | 0.641222 (0.5481-0.754491) |
| r6_t2r_full | calibrated_fp | fp | 0.524418 | 0.474845 | 0.0421026 | -0.0428223 | 1.33108 | 0.968349 | 0.499985 (0.410897-0.587935) |
| r6_t2r_full | calibrated_fp | amp_large_err | 0.608971 | 0.612049 | 0.164681 | 0.239078 | 2.54302 | 1.86538 | 0.613984 (0.56957-0.66957) |
| r6_t2r_full | calibrated_amp | fp | 0.586311 | 0.5141 | 0.148823 | 0.0240027 | 1.9891 | 1.11058 | 0.550244 (0.466394-0.65524) |
| r6_t2r_full | calibrated_amp | amp_large_err | 0.69034 | 0.631944 | 0.313798 | 0.232741 | 4.18254 | 2.15009 | 0.642733 (0.558216-0.75114) |
| r6_t2r_full | peak_height | fp | 0.611021 | 0.555759 | 0.19143 | 0.0949225 | 1.82051 | 1.21255 | 0.572567 (0.506326-0.672268) |
| r6_t2r_full | peak_height | amp_large_err | 0.694641 | 0.598985 | 0.348328 | 0.135622 | 3.24539 | 1.64214 | 0.629344 (0.529301-0.755279) |
| r6_t2r_full | brightness | fp | 0.464891 | 0.484742 | -0.0605367 | -0.0259744 | 0.958773 | 0.979425 | 0.522067 (0.467609-0.586741) |
| r6_t2r_full | brightness | amp_large_err | 0.459229 | 0.438203 | -0.0650021 | -0.0440158 | 0.908514 | 0.767462 | 0.529413 (0.504091-0.557265) |
| r6_t2r_full | random | fp | 0.499023 | 0.503173 | -0.00168482 | 0.00540198 | 0.980083 | 1.02472 | 0.499483 (0.48988-0.514701) |
| r6_t2r_full | random | amp_large_err | 0.5109 | 0.499581 | 0.0130003 | -0.00397747 | 1.1196 | 1.00455 | 0.487597 (0.462342-0.499147) |
| unet3d_l1_psis_ky4 | sigma_dff | fp | 0.552175 | 0.700563 | 0.0880422 | 0.24369 | 1.57879 | 1.33065 | 0.546025 (0.5-0.59468) |
| unet3d_l1_psis_ky4 | sigma_dff | amp_large_err | 0.720474 | 0.889846 | 0.340417 | 0.680382 | 3.71535 | 2.17892 | 0.581682 (0.481537-0.674398) |
| unet3d_l1_psis_ky4 | rel_unc | fp | 0.597268 | 0.700516 | 0.164133 | 0.224616 | 2.27523 | 1.27837 | 0.625769 (0.544791-0.680168) |
| unet3d_l1_psis_ky4 | rel_unc | amp_large_err | 0.65552 | 0.717879 | 0.260271 | 0.0370121 | 2.61276 | 1.43626 | 0.327369 (0.0425039-0.713241) |
| unet3d_l1_psis_ky4 | calibrated_fp | fp | 0.567576 | 0.677276 | 0.114029 | 0.198582 | 1.58212 | 1.27891 | 0.624919 (0.573466-0.675773) |
| unet3d_l1_psis_ky4 | calibrated_fp | amp_large_err | 0.545089 | 0.719873 | 0.0483371 | 0.275884 | 2.20698 | 1.63015 | 0.406712 (0.0501139-0.689169) |
| unet3d_l1_psis_ky4 | calibrated_amp | fp | 0.574799 | 0.673449 | 0.126217 | 0.194296 | 1.62979 | 1.25909 | 0.628726 (0.571113-0.675402) |
| unet3d_l1_psis_ky4 | calibrated_amp | amp_large_err | 0.562339 | 0.711285 | 0.0771084 | 0.231621 | 2.22118 | 1.60813 | 0.394957 (0.0468421-0.713707) |
| unet3d_l1_psis_ky4 | peak_height | fp | 0.543064 | 0.450437 | 0.0726668 | -0.0555199 | 1.12637 | 0.955669 | 0.576759 (0.464852-0.648002) |
| unet3d_l1_psis_ky4 | peak_height | amp_large_err | 0.457614 | 0.196123 | -0.0357342 | -0.674421 | 0.84473 | 0.664416 | 0.280906 (0.101896-0.578729) |
| unet3d_l1_psis_ky4 | brightness | fp | 0.507416 | 0.702827 | 0.0125135 | 0.355405 | 1.31868 | 1.34331 | 0.550644 (0.5-0.594675) |
| unet3d_l1_psis_ky4 | brightness | amp_large_err | 0.664349 | 0.824752 | 0.271085 | 0.640321 | 2.95248 | 1.55696 | 0.578069 (0.463792-0.674079) |
| unet3d_l1_psis_ky4 | random | fp | 0.503279 | 0.499235 | 0.00553327 | -0.000856506 | 1.01958 | 0.999091 | 0.497698 (0.493652-0.508304) |
| unet3d_l1_psis_ky4 | random | amp_large_err | 0.500314 | 0.505934 | -0.0145832 | 0.00690751 | 1.01143 | 0.99169 | 0.490684 (0.452571-0.535723) |

### 3.3 Calibration fit summary (00.08 calib only; no test fitting)

| arm | n_calib_events | cal_fp n_pos / rate | cal_fp coefs (log sigma_dff, log rel_unc, log sigma_adu) | cal_fp intercept | cal_amp n_pos / rate | cal_amp coefs | cal_amp intercept |
| --- | ---: | --- | --- | ---: | --- | --- | ---: |
| r5_t0_corrected | 20831 | 17079 / 0.819884 | (0.0317194, 0.0372709, -0.0114845) | 1.51663 | 1130 / 0.301173 | (-0.00663102, 0.150175, -0.00920937) | -0.845765 |
| r6_t1r_control | 9462 | 7273 / 0.768654 | (0.0710804, 0.0742546, -0.000388348) | 1.20485 | 754 / 0.34445 | (0.0233411, 0.155518, 0.0895423) | -0.648714 |
| r6_t2r_full | 17844 | 14879 / 0.833838 | (0.0575866, 0.0347153, 0.00996152) | 1.615 | 1060 / 0.357504 | (0.0161796, 0.155069, 0.0140336) | -0.589382 |
| unet3d_l1_psis_ky4 | 145817 | 139528 / 0.956871 | (0.0545775, 0.0247051, 0.0516107) | 3.10644 | 4761 / 0.757036 | (0.205721, 0.0888648, 0.20095) | 1.19011 |

## 4. Cross-check against the R6 unified eval JSONs

Re-running `evaluate_traces_against_frozen_catalog(raw_roi0)` on the cached `mu` of the 4 U arms must reproduce the stored JSON `event_f1` / `tp` / `fp` exactly (integrity check).

| arm | movie | factor | recomputed event_f1 | JSON event_f1 | abs diff | tp / fp (recomputed) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| r5_t0_corrected | neurofinder.01.00 | 1x | 0.497738 | 0.497738 | 4.43439e-07 | 2090 / 1745 |
| r5_t0_corrected | neurofinder.01.00 | 6x | 0.348937 | 0.348892 | 4.52138e-05 | 1338 / 1768 |
| r5_t0_corrected | neurofinder.01.01 | 1x | 0.510838 | 0.511101 | 0.000263177 | 3429 / 2357 |
| r5_t0_corrected | neurofinder.01.01 | 6x | 0.440418 | 0.440431 | 1.32668e-05 | 3269 / 3937 |
| r5_t0_corrected | neurofinder.02.01 | 1x | 0.500585 | 0.500585 | 2.04678e-07 | 1712 / 1704 |
| r5_t0_corrected | neurofinder.02.01 | 6x | 0.344574 | 0.344828 | 0.000253586 | 1124 / 1976 |
| r5_t0_corrected | neurofinder.03.00 | 1x | 0.443823 | 0.44418 | 0.000357357 | 3174 / 2789 |
| r5_t0_corrected | neurofinder.03.00 | 6x | 0.250263 | 0.250202 | 6.05709e-05 | 1545 / 2462 |
| r5_t0_corrected | neurofinder.04.00 | 1x | 0.635461 | 0.635776 | 0.000315202 | 2016 / 895 |
| r5_t0_corrected | neurofinder.04.00 | 6x | 0.460703 | 0.461318 | 0.000615461 | 1612 / 1952 |
| r6_t1r_control | neurofinder.01.00 | 1x | 0.477923 | 0.477683 | 0.000239621 | 1997 / 1797 |
| r6_t1r_control | neurofinder.01.00 | 6x | 0.343203 | 0.343203 | 1.16375e-07 | 1333 / 1872 |
| r6_t1r_control | neurofinder.01.01 | 1x | 0.438869 | 0.438833 | 3.63217e-05 | 2624 / 1695 |
| r6_t1r_control | neurofinder.01.01 | 6x | 0.403357 | 0.403296 | 6.10513e-05 | 2643 / 2823 |
| r6_t1r_control | neurofinder.02.01 | 1x | 0.469363 | 0.469363 | 3.72589e-07 | 1375 / 1060 |
| r6_t1r_control | neurofinder.02.01 | 6x | 0.302369 | 0.302472 | 0.000103293 | 887 / 1556 |
| r6_t1r_control | neurofinder.03.00 | 1x | 0.458698 | 0.458776 | 7.82137e-05 | 3193 / 2389 |
| r6_t1r_control | neurofinder.03.00 | 6x | 0.196331 | 0.196494 | 0.000163089 | 1204 / 2721 |
| r6_t1r_control | neurofinder.04.00 | 1x | 0.509535 | 0.509906 | 0.000370573 | 1376 / 591 |
| r6_t1r_control | neurofinder.04.00 | 6x | 0.424358 | 0.424426 | 6.80204e-05 | 1331 / 1508 |
| r6_t2r_full | neurofinder.01.00 | 1x | 0.504536 | 0.504699 | 0.000163454 | 2308 / 2278 |
| r6_t2r_full | neurofinder.01.00 | 6x | 0.353554 | 0.353554 | 6.34406e-08 | 1527 / 2548 |
| r6_t2r_full | neurofinder.01.01 | 1x | 0.521964 | 0.522107 | 0.000143379 | 3636 / 2657 |
| r6_t2r_full | neurofinder.01.01 | 6x | 0.452845 | 0.452742 | 0.000103346 | 3378 / 3902 |
| r6_t2r_full | neurofinder.02.01 | 1x | 0.500082 | 0.500082 | 1.96285e-07 | 1521 / 1138 |
| r6_t2r_full | neurofinder.02.01 | 6x | 0.345047 | 0.345099 | 5.22274e-05 | 1139 / 2039 |
| r6_t2r_full | neurofinder.03.00 | 1x | 0.461046 | 0.461036 | 9.94954e-06 | 3601 / 3680 |
| r6_t2r_full | neurofinder.03.00 | 6x | 0.225338 | 0.225338 | 2.53383e-07 | 1374 / 2481 |
| r6_t2r_full | neurofinder.04.00 | 1x | 0.623842 | 0.623444 | 0.000398332 | 2054 / 1097 |
| r6_t2r_full | neurofinder.04.00 | 6x | 0.440688 | 0.440688 | 4.0233e-07 | 1551 / 2054 |
| unet3d_l1_psis_ky4 | neurofinder.01.00 | 1x | 0.42439 | 0.42439 | 4.52663e-07 | 1486 / 954 |
| unet3d_l1_psis_ky4 | neurofinder.01.00 | 6x | 0.126012 | 0.126026 | 1.43793e-05 | 3392 / 45881 |
| unet3d_l1_psis_ky4 | neurofinder.01.01 | 1x | 0.419335 | 0.419475 | 0.000139991 | 2364 / 1272 |
| unet3d_l1_psis_ky4 | neurofinder.01.01 | 6x | 0.419054 | 0.418956 | 9.78756e-05 | 3576 / 5852 |
| unet3d_l1_psis_ky4 | neurofinder.02.01 | 1x | 0.484543 | 0.484543 | 4.13249e-07 | 1536 / 1380 |
| unet3d_l1_psis_ky4 | neurofinder.02.01 | 6x | 0.131227 | 0.131236 | 9.24358e-06 | 2862 / 37333 |
| unet3d_l1_psis_ky4 | neurofinder.03.00 | 1x | 0.451416 | 0.451238 | 0.000177891 | 3108 / 2322 |
| unet3d_l1_psis_ky4 | neurofinder.03.00 | 6x | 0.216821 | 0.216699 | 0.000121971 | 1396 / 3141 |
| unet3d_l1_psis_ky4 | neurofinder.04.00 | 1x | 0.613486 | 0.613486 | 2.70421e-07 | 1765 / 555 |
| unet3d_l1_psis_ky4 | neurofinder.04.00 | 6x | 0.446043 | 0.44597 | 7.27531e-05 | 1364 / 1318 |

Max |recomputed - JSON| event_f1 = `0.000615461` over 40/40 matched cells.

## 5. Honest boundaries and negative results

- **TYX-S**: measured on expert Neurofinder ROI masks with the fixed `raw_roi0` projections; these are ROI-mask-based structural fidelity metrics, NOT automatic segmentation performance (no ROI mask is used as model input).  The ring/valley metrics depend on the expert ROI geometry and on the 25 px neighbour radius; `neighbor_valley_depth` can be negative when two somata have no intensity valley between them.
- **M**: single-forward pre-stitch diagnostic on the SAME predictions (no retraining ablation); the four modes are algebraic fusion rules on the same model prior and observations.  `soft` equals the stored default `mu` exactly (`max|soft − stored_mu| = 0.0`), so pre-stitch removes cross-fusion-mode stitching-order differences; however the residual tile-boundary gradient ratio remains > 1 on 6x `soft` (see Section 2.3: `r6_t2r_full` 1.47–2.17 mean 1.805; `r5_t0_corrected` 1.33–4.23 mean 2.349, `02.01` up to 4.231 vs clean_ref) and is honestly reported as a residual tile-seam limitation.
- **U intensity calibration**: the main table is a TRUE `raw_roi0` physical-domain recalibration (`q90_raw_roi0` fitted on 00.08 calib [1700,3336) only; no `dark_b0`, ROI-level non-negative clamp, shared frozen `f0_floor`).  Legacy eval-JSON old-domain values are kept only in the sensitivity table and `legacy_*` columns and are never mixed with the main values.  Coverage below 0.90 or wide intervals are reported as-is.
- **U event-level risk**: calibration uses ONLY the 00.08 calibration segment; test movies are never used to fit any parameter.  If AUROC is close to 0.5 (or below simple baselines), the event-level uncertainty ranking is a weak/negative result and is reported without softening.
- **Sample size**: 5 test movies, 4 external movies, 4 rooms; 01.00 and 01.01 share the Hausser_UCL room and are averaged before the 4-room equal sensitivity.  No significance claims are made.

Runtime: ~400 s wall (calibration + 10 worker tasks, workers=8; CSVs produced by the run, md re-rendered from those completed CSVs after a render-only format fix); catalog SHA verification passed for all processed movies.

