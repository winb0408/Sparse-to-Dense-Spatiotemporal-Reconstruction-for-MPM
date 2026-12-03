# SPUR-MPM v2 Package Namespace

This package isolates all SPUR-MPM v2 code, configurations, caches, and run outputs from the frozen legacy v1 implementation (`PUR-MPM`, `E000–E027`).

## Isolation Guarantees

- **Git branch**: developed on dedicated branch `spur-mpm-v2` (leaving `PUR-MPM` untouched).
- **Storage off `/ssd1`**: `runs_v2/`, `cache_v2/`, and `data_v2/` are symlinks backed on `/data2/wjb/` (`SPUR_MPM_v2_workspace` & `SPUR_MPM_v2_data`) to protect `/ssd1`.
- **Runtime guards (`isolation.py`)**: refuses writes to any v1 protected path, bans hardware-unstable GPU 2, refuses silent CPU fallback unless `SPUR_ALLOW_CPU=1`, checks disk headroom, and passes AST import-isolation checks (zero legacy `spur_mpm.*` imports).

## Modules

- `isolation.py`, `config.py`, `seeding.py`: Runtime isolation guards, config merging/hashing/provenance, deterministic seeding.
- `sampling.py`: Phase-Staggered Interleaved Sparse Scanning (`PSIS` for `TYX`, `Staggered-YZ` & `staggered_z_planes` for `ZYX`), `Static` baselines, `I0` anisotropic interpolation, and mandatory `I0 + opt Gaussian` null-hypothesis baseline.
- `physics/pg_dc.py`: Poisson-Gaussian noise variance estimator (paired & unpaired sparse-line) and differentiable Bayesian MMSE Soft Data Consistency (`PG-DC`).
- `models/`: `ADReconStruct` (`ZYX`, FiLM physics conditioning + PG-DC), `ADReconFunc` (`TYX`, Mask-Normalized Baseline Anchor + Anatomy-Gated Spatial Attention + zero temporal downsampling + PG-DC), plus fair baselines (`UNet3DBaseline`, `IRISStaticBaseline`).
- `losses/`: Heteroscedastic `beta-NLL`, `StructuralFidelityLoss` (missing Charbonnier + anisotropic gradient + differentiable 3D `soft-clDice`), and `FunctionalFidelityLoss` (temporal high-pass `H_t`, `∂t`, active-patch Pearson `r`, anti-bleed correlation matrix regularization).
- `uncertainty/`: Deep Ensemble aleatoric/epistemic decomposition, variance temperature scaling, Split Conformal calibration, Risk-Coverage (`AURC`), and spatially correlated ROI `ΔF/F(t) ± q·σ(t)` envelope propagation.
- `metrics/`: Full/missing PSNR, SSIM, HF-GC; Expert-GT 3D Dice, clDice, Skeleton P/R/F1, exact Betti (`Δβ0, Δβ1`), radius error, dendritic spine F1, depth curves; functional `ΔF/F` Pearson `r`/nRMSE/cosine, peak attenuation, onset lag, event F1, and near-neighbor (`<30 µm`) cross-talk `Δr_near`.
- `data/`: Unified multi-format I/O (TIFF, pure-Python NIfTI-1 `.nii.gz`, DeepD3 `.d3set`/HDF5, Neurofinder `regions.json`), strict zero-leakage group k-fold splitter, automated `data_v2/` audit (`manifest_v2.json`), and separate `ZYX`/`TYX` PyTorch datasets.
- `train.py`, `evaluate.py`: Optimizer-update-synchronized trainer (fixes v1 `grad_accum` + cosine LR desync bug) and overlap-tiled single/ensemble evaluator.
- `scripts/`: `audit_v2_data.py`, `prepare_v2_splits.py`, `run_phase0_check.py`.

## Quick Commands

```bash
# 1. Gate 0 full verification (isolation + parameter budgets + pytest)
python -m spur_mpm.v2.scripts.run_phase0_check

# 2. Audit existing local & newly uploaded datasets under data_v2/
python -m spur_mpm.v2.scripts.audit_v2_data

# 3. Generate verified zero-leakage k-fold splits in cache_v2/splits/
python -m spur_mpm.v2.scripts.prepare_v2_splits
```
