# SPUR-MPM v2 Phase 3 Physical Shot-Noise & PG-DC Calibration Report

Generated UTC: `2026-12-02T09:23:28.511422+00:00`

## 1. MPM-3P-SQH (3 Multi-Resolution Ultra-Low-Photon 3P Recordings)

> **Honest Physical Note (R1-03)**: Because the clean target is the *static* multi-frame average, the 9-frame temporal average `No-DC (Prior)` already accumulates ~9× photons and strictly exceeds single-frame fusion across all 6 combinations of `k_y ∈ {2, 4}` (`No-DC > PG-DC > Hard-DC`; at `k_y=4`, `PG-DC − No-DC = −1.26 / −1.18 / −0.28 dB`, at `k_y=2`, `−2.12 / −2.04 / −0.54 dB`). Thus `MPM-3P-SQH` verifies PG-DC's physical shot-noise de-striping against `Hard-DC` (`+2.92 / +2.38 / +1.41 dB`, striping cut `49–60%`), while proving PG-DC beats *both* `Hard-DC` and `No-DC` (preventing transient peak damping) requires dynamic calcium movies in Phase 2. Additionally, `SQH_M3_512` exhibits slow temporal drift (`1/N` slope `-0.148`, `R² = -7.88`, split shift `τ = 98.08`, `PICP = 0.995`, `ECE = 0.439`), and local files (`CellVideo 1(128/256/512).tif`) carry no animal-ID metadata, so they are reported as 3 multi-resolution 3P recordings rather than 3 verified independent mice.

| Recording ID | Shape (T,H,W) | Dark $b_0$ (ADU) | Photons/px (All / Top-10% FG) | Paired PTC $R^2$ | Norm $\alpha$ (Paired / Unpaired PSIS-X) | $1/N$ Slope ($R^2$) | PSIS $k_y=4$ PSNR (I0 / Hard-DC / PG-DC / No-DC Prior) | Striping Ratio (Hard → PG) | PICP@90% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SQH_M1_128 | 5000×128×128 | 9231 | 0.42 / 1.22 | **0.9664** | 0.1730 / 0.1771 | -0.616 (0.9706) | 12.21 / 15.32 / **18.23** / **19.49** dB | 5.29× → **2.57×** | 0.909 |
| SQH_M2_256 | 3191×256×256 | 9047 | 0.14 / 0.50 | **0.9996** | 0.3185 / 0.2669 | -0.648 (0.9853) | 9.22 / 12.10 / **14.48** / **15.66** dB | 8.54× → **4.34×** | 0.894 |
| SQH_M3_512* | 800×512×512 | 6233 | 0.13 / 0.24 | **0.9677** | 0.2844 / 0.2008 | -0.148 (-7.8797)* | 2.47 / 4.34 / **5.75** / **6.04** dB | 5.33× → **2.13×** | 0.995* |

## 2. FMD Two-Photon (Multi-SNR `raw / avg2 / avg4 / avg8 / avg16` vs `gt`)

| Subset | $1/N$ Log-Log Slope | $1/N$ $R^2$ | Raw Paired $\alpha$ ($R^2$) | Raw Sparse-X Unpaired $\alpha$ ($R^2$) | Raw → Avg16 MSE |
|---|---:|---:|---:|---:|---:|
| TwoPhoton_BPAE_B | -0.920 | **0.9900** | 0.02839 (0.9173) | 0.02938 (0.8692) | 0.00260 → 0.00018 |
| TwoPhoton_BPAE_G | -0.841 | **0.9811** | 0.02401 (0.9676) | 0.02445 (0.9424) | 0.00282 → 0.00025 |
| TwoPhoton_BPAE_R | -0.957 | **0.9974** | 0.01489 (0.8378) | 0.01572 (0.8239) | 0.00066 → 0.00004 |
| TwoPhoton_MICE | -1.010 | **0.9984** | 0.02934 (0.8924) | 0.02926 (0.8005) | 0.00321 → 0.00018 |

## 3. Dryad 3P Vasculature (3 Independent Mice `M1 / M2 / M3`, Normalized Domain)

| Mouse | Stacks | Dense Fast-X $\alpha$ / $\sigma_r^2$ ($R^2$) | 25% Staggered Fast-X $\alpha$ / $\sigma_r^2$ ($R^2$) | Depth SNR (0–300 / 300–600 / 600–900 µm) |
|---|---:|---:|---:|---:|
| M1 | 4 | 0.00784 / 1.07e-04 (**0.8267**) | 0.00781 / 1.10e-04 (**0.8257**) | 21.3 / 13.0 / 5.5 |
| M2 | 4 | 0.01561 / 7.10e-05 (**0.9901**) | 0.01559 / 7.20e-05 (**0.9901**) | 20.1 / 10.8 / 6.0 |
| M3 | 2 | 0.01856 / 0.00e+00 (**0.9597**) | 0.01858 / 0.00e+00 (**0.9592**) | 20.6 / 5.0 / 3.4 |

## 4. Phase 3 Pseudocolor & Physics Calibration Figures

- Real ultra-low-photon 3P (`MPM-3P-SQH`, 3 multi-resolution recordings, PSIS $k_y=4$) Hard-DC striping vs PG-DC de-striping, `No-DC (9-Frame Prior)`, & calibrated posterior $\tilde{\sigma}$ (`inferno` / `plasma`): [fig1_phase3_sqh_pgdc_destriping_pseudocolor.png](../../figures/v2/phase3_shot_noise/fig1_phase3_sqh_pgdc_destriping_pseudocolor.png)
- 6-panel detector physics verification (PTC linearity, FMD $1/N$ scaling, blind 25%-sparse fast-X $\alpha$ parity, SQH PSNR & striping suppression, Dryad depth SNR decay): [fig2_phase3_ptc_and_scaling_laws.png](../../figures/v2/phase3_shot_noise/fig2_phase3_ptc_and_scaling_laws.png)
