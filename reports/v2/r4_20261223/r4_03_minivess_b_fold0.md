# R4-03 MiniVess Fold 0 A/B/C 采样条件配对比较

- fold=0, test volumes=14
- A=static ky=2,kz=2; B=static ky=4,kz=1; C=staggered_yz ky=2,kz=2; dist_map normalization scale frozen at max(2*dy,2*dz)
- common_missing = intersection of the three arms' unobserved masks; unique_missing = missing in this arm but observed by at least one other arm.
- B-A isolates row/layer allocation at equal 25% budget (same static phase); C-B isolates phase rotation with full-layer coverage.

| Arm | PSNR full | PSNR missing | PSNR common-miss | PSNR unique-miss | clDice | Skel F1 | Skel Rec | Skel Prec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A_static_ky2kz2 | 31.590 | 30.310 | 30.440 | 30.135 | 0.8299 | 0.6320 | 0.6037 | 0.6724 |
| B_static_ky4kz1 | 32.197 | 30.948 | 31.016 | 30.857 | 0.8660 | 0.6755 | 0.6617 | 0.7010 |
| C_staggered_yz | 32.269 | 31.020 | 31.029 | 31.008 | 0.8681 | 0.6820 | 0.6611 | 0.7158 |

| Paired delta (14 volumes) | d(clDice) | d(Skel F1) | d(PSNR missing) | d(PSNR full) | d(PSNR common-miss) | d(PSNR unique-miss) |
|---|---:|---:|---:|---:|---:|---:|
| B_minus_A | +0.0361 (11/14) | +0.0435 | +0.638 | +0.607 | +0.576 | +0.722 |
| C_minus_B | +0.0021 (7/14) | +0.0065 | +0.072 | +0.072 | +0.013 | +0.151 |
| C_minus_A | +0.0382 (12/14) | +0.0500 | +0.711 | +0.680 | +0.589 | +0.873 |

- Odd-Z actual sampling: 10 odd-Z test volumes per arm; odd-Z plane-observation fraction A=0.2574 (some planes contain two observed phases? exact per-volume sampled rows), B=0.2500, C=0.2500 (see JSON sampling_stats for per-volume values).
- Note: A (static ky=2,kz=2) leaves 50% of Z planes empty; B (static ky=4,kz=1) and C (staggered_yz ky=2,kz=2) both cover every Z plane, so the C-B difference tests phase rotation alone while B-A tests layer allocation at fixed phase.
- No statistical significance claimed for C-B (near-equality, n=14); repeat across full 5 folds needed for main-text claims.
