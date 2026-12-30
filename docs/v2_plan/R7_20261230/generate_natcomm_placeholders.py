#!/usr/bin/env python3
"""Generate Nature Communications-compliant placeholder figure layouts and empty
Source Data CSV schemas for SPUR-MPM v2 (R7).

Usage:
    python docs/v2_plan/R7_20261230/generate_natcomm_placeholders.py \
        --out-dir reports/v2/r7_20261230

Outputs:
    - <out-dir>/figures/fig{1..6}_*_placeholder.{pdf,png}  (180 mm width, 300 dpi, editable PDF fonts)
    - <out-dir>/source_data/source_data_fig{1..6}_*.csv    (header-locked empty source data templates)
    - <out-dir>/tables/table{1,2}_*.csv                    (header-locked table templates)
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

# ---------------------------------------------------------------------------
# Nature Communications global typography & color palette
# ---------------------------------------------------------------------------
MM_TO_IN = 1.0 / 25.4
DOUBLE_COL_MM = 180.0

PALETTE = {
    "ours": "#C25759",        # Muted scientific crimson (PhysLite-3D)
    "t0": "#599CB4",          # Muted steel blue (R6 T0 lightweight)
    "t2r": "#7E6B9E",         # Muted plum (23.4M pretrained T2R)
    "unet": "#7A8B6E",        # Muted olive (UNet3D-L1)
    "analytic": "#8C96A0",    # Cool slate gray (I0_psis_st)
    "gauss": "#D4A359",       # Warm ochre (I0_gauss)
    "ref": "#222222",         # Charcoal black (Dense Ref / Oracle)
    "grid": "#E5E7EB",
    "placeholder_bg": "#F8FAFC",
    "placeholder_edge": "#CBD5E1",
}

def apply_natcomm_rcparams() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.0,
        "axes.titlesize": 7.5,
        "axes.labelsize": 7.0,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "savefig.edgecolor": "#FFFFFF",
        "pdf.fonttype": 42,   # Editable TrueType text in Illustrator/Inkscape
        "ps.fonttype": 42,
    })


def style_placeholder_panel(
    ax: plt.Axes,
    panel_letter: str,
    title: str,
    source_csv: str,
    notes: str,
    dark_microscopy: bool = False,
) -> None:
    """Render a clean Nature Communications placeholder panel with explicit data binding."""
    bg = "#111827" if dark_microscopy else PALETTE["placeholder_bg"]
    fg = "#F9FAFB" if dark_microscopy else "#1E293B"
    sub_fg = "#94A3B8" if dark_microscopy else "#64748B"

    ax.set_facecolor(bg)
    for spine in ["top", "right", "bottom", "left"]:
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color(PALETTE["placeholder_edge"])
        ax.spines[spine].set_linewidth(0.6)
        ax.spines[spine].set_linestyle("--")
    ax.set_xticks([])
    ax.set_yticks([])

    # Lowercase bold panel label outside top-left (Nature Communications standard)
    ax.text(
        -0.02, 1.04, panel_letter,
        transform=ax.transAxes,
        fontsize=8.5, fontweight="bold", color="#000000",
        ha="left", va="bottom",
    )
    ax.text(
        0.04, 1.04, title,
        transform=ax.transAxes,
        fontsize=7.0, fontweight="normal", color="#111827",
        ha="left", va="bottom",
    )

    ax.text(
        0.5, 0.56, f"[PENDING R7 DATA]\n{notes}",
        transform=ax.transAxes,
        fontsize=6.8, color=fg,
        ha="center", va="center", linespacing=1.4,
    )
    ax.text(
        0.5, 0.14, f"Source Data: {source_csv}",
        transform=ax.transAxes,
        fontsize=5.8, color=sub_fg, style="italic",
        ha="center", va="center",
    )
    if dark_microscopy:
        # Scale bar slot in bottom-right
        ax.plot([0.78, 0.94], [0.08, 0.08], transform=ax.transAxes, color="#FFFFFF", lw=1.6)
        ax.text(
            0.86, 0.11, "Scale bar (um)",
            transform=ax.transAxes, fontsize=5.5, color="#FFFFFF",
            ha="center", va="bottom",
        )


def save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(fig_dir / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1–6 Skeleton Generators
# ---------------------------------------------------------------------------
def build_fig1_placeholder(out_dir: Path) -> None:
    fig = plt.figure(figsize=(DOUBLE_COL_MM * MM_TO_IN, 125.0 * MM_TO_IN))
    gs = gridspec.GridSpec(2, 12, figure=fig, height_ratios=[1.05, 1.0], wspace=0.9, hspace=0.45)

    style_placeholder_panel(
        fig.add_subplot(gs[0, 0:4]), "a", "Low-photodamage sparse MPM concept",
        "schematic_only", "Dense vs Sparse EOM blanking\n(Thermal & phototoxicity bottleneck)",
        dark_microscopy=True,
    )
    style_placeholder_panel(
        fig.add_subplot(gs[0, 4:12]), "b", "Unified PhysLite-3D (~0.8M) architecture",
        "schematic_only", "Blind noise FiLM + I0_st gated residual + LOO-v2\n+ 2-Stage Unrolled PG-DC + beta-NLL & Hessian/AR(1) priors",
    )
    style_placeholder_panel(
        fig.add_subplot(gs[1, 0:6]), "c", "Hardware acquisition speedup vs ky",
        "source_data_fig1_c_speedup.csv", "2PM Resonant-Galvo vs 3PM Galvo-Galvo\nEffective speedup band (with flyback dead-time)",
    )
    style_placeholder_panel(
        fig.add_subplot(gs[1, 6:12]), "d", "Thermal & nonlinear photodamage reduction",
        "source_data_fig1_d_photodamage.csv", "ky * D^(1/m) thermal load & ky * D photodose\nHighlighting ky=4, 1x (4x) & ky=4, 6x (7.3x 3P / 9.8x 2P)",
    )
    save_figure(fig, out_dir, "fig1_framework_and_photodamage_placeholder")


def build_fig2_placeholder(out_dir: Path) -> None:
    fig = plt.figure(figsize=(DOUBLE_COL_MM * MM_TO_IN, 155.0 * MM_TO_IN))
    gs = gridspec.GridSpec(3, 12, figure=fig, height_ratios=[1.15, 1.05, 1.0], wspace=0.9, hspace=0.48)

    style_placeholder_panel(
        fig.add_subplot(gs[0, 0:12]), "a", "Dryad 3P deep-brain vessels (shallow / mid / deep + XZ, shared LUT)",
        "source_data_fig2_a_dryad_roi_manifest.csv",
        "5 columns: Dense Ref | Sparse 25% | I0+Gauss | UNet3D-L1 | PhysLite-3D + |Error| (magenta/magma)",
        dark_microscopy=True,
    )
    style_placeholder_panel(
        fig.add_subplot(gs[1, 0:7]), "b", "MiniVess 3D capillary (<6 um) & bifurcation zooms",
        "source_data_fig2_b_minivess_roi_manifest.csv",
        "Pseudocolor intensity + frozen 3D seg skeleton TP/FN/FP overlay",
        dark_microscopy=True,
    )
    style_placeholder_panel(
        fig.add_subplot(gs[1, 7:12]), "c", "MiniVess 5-fold (n=70) PSNR & topology",
        "source_data_fig2_c_minivess_metrics.csv",
        "Paired dots: Missing PSNR, 3D Dice, clDice, Radius err\nwith Oracle Dense upper bound",
    )
    style_placeholder_panel(
        fig.add_subplot(gs[2, 0:6]), "d", "Stratified gain by vessel diameter & depth",
        "source_data_fig2_d_diameter_depth.csv",
        "Trunk (>=6 um) vs Capillary (<6 um) & 0-300/300-600/600-900 um",
    )
    style_placeholder_panel(
        fig.add_subplot(gs[2, 6:12]), "e", "FG-only risk-coverage & 8x8 Patch rho",
        "source_data_fig2_e_fg_uncertainty.csv",
        "100/95/90/85/80% grid vs random & sqrt(mu) trivial baseline",
    )
    save_figure(fig, out_dir, "fig2_layer1_vessel_structure_placeholder")


def build_fig3_placeholder(out_dir: Path) -> None:
    fig = plt.figure(figsize=(DOUBLE_COL_MM * MM_TO_IN, 125.0 * MM_TO_IN))
    gs = gridspec.GridSpec(2, 12, figure=fig, height_ratios=[0.95, 1.05], wspace=0.9, hspace=0.48)

    style_placeholder_panel(
        fig.add_subplot(gs[0, 0:4]), "a", "Equal 25% line budget (P-A / P-B / P-C)",
        "schematic_only", "P-A (ky1,kt4) | P-B (ky2,kt2) | P-C (ky4,kt1)\nScan geometry & frame-switch overhead",
    )
    style_placeholder_panel(
        fig.add_subplot(gs[0, 4:12]), "b", "Symmetric analytic vs neural Event F1 (1x & 6x)",
        "source_data_fig3_b_symmetric_budget.csv",
        "5 movies / 4 labs paired decomposition: sampling gain + neural gain + total gain",
    )
    style_placeholder_panel(
        fig.add_subplot(gs[1, 0:4]), "c", "6x 19-point FROC + 31-shift null",
        "source_data_fig3_c_froc.csv", "Recall vs FP/min/cell (fixed z=1.5..6.0) + circular null P95",
    )
    style_placeholder_panel(
        fig.add_subplot(gs[1, 4:8]), "d", "Short vs long event recall & onset lag",
        "source_data_fig3_d_duration_lag.csv", "Event duration strata & onset lag (ms)",
    )
    style_placeholder_panel(
        fig.add_subplot(gs[1, 8:12]), "e", "Photodamage-fidelity Pareto frontier",
        "source_data_fig3_e_pareto.csv", "Thermal reduction (2P/3P) vs 6x Event F1 & peak fidelity",
    )
    save_figure(fig, out_dir, "fig3_layer2_equal_budget_and_pareto_placeholder")


def build_fig4_placeholder(out_dir: Path) -> None:
    fig = plt.figure(figsize=(DOUBLE_COL_MM * MM_TO_IN, 160.0 * MM_TO_IN))
    gs = gridspec.GridSpec(3, 12, figure=fig, height_ratios=[1.1, 1.0, 1.0], wspace=0.9, hspace=0.48)

    style_placeholder_panel(
        fig.add_subplot(gs[0, 0:12]), "a", "Representative raw-ADU & dF/F traces (1x Bright-Large vs 6x Dim-Small)",
        "source_data_fig4_a_traces.csv",
        "Top: 1x Bright-Large soma (zero degradation vs I0_st)\nBottom: 6x Dim-Small soma (peak recovery + FP suppression + 90% CI band)",
    )
    style_placeholder_panel(
        fig.add_subplot(gs[1, 0:6]), "b", "Six-condition operating matrix (ky={2,4,8} x {1x,6x})",
        "source_data_fig4_b_six_conditions.csv", "3-seed mean +- SD across 6 arms (Analytic, UNet3D, T0, T2R, PhysLite-3D)",
    )
    style_placeholder_panel(
        fig.add_subplot(gs[1, 6:12]), "c", "Zero-leakage 4-quadrant ROI stratification",
        "source_data_fig4_c_roi_strata.csv", "Delta Event F1 vs best analytic:\n1x Bright-Large | 1x Dim-Small | 6x Bright-Large | 6x Dim-Small",
    )
    style_placeholder_panel(
        fig.add_subplot(gs[2, 0:6]), "d", "Peak shrinkage decomposition (Matched-TP vs All-Ref)",
        "source_data_fig4_d_peak_decomp.csv", "Raw-ADU signed peak error (%) median [IQR]",
    )
    style_placeholder_panel(
        fig.add_subplot(gs[2, 6:12]), "e", "Cross-lab zero-shot & LOLO-3 generalization",
        "source_data_fig4_e_cross_lab.csv", "Per-movie dots (02.01, 01.00, 01.01, 03.00 CA1-6f, 04.00) + LOLO-3",
    )
    save_figure(fig, out_dir, "fig4_layer2_calcium_fidelity_strata_placeholder")


def build_fig5_placeholder(out_dir: Path) -> None:
    fig = plt.figure(figsize=(DOUBLE_COL_MM * MM_TO_IN, 135.0 * MM_TO_IN))
    gs = gridspec.GridSpec(2, 12, figure=fig, height_ratios=[1.05, 1.0], wspace=0.9, hspace=0.48)

    style_placeholder_panel(
        fig.add_subplot(gs[0, 0:6]), "a", "6x tight neighbor soma pair & cross-section profile",
        "source_data_fig5_a_soma_profile.csv",
        "Peak-frame pseudocolor + line profile valley depth & unidirectional crosstalk",
        dark_microscopy=True,
    )
    style_placeholder_panel(
        fig.add_subplot(gs[0, 6:12]), "b", "Mechanism ablation forest plot (paired delta)",
        "source_data_fig5_b_ablation.csv", "Full vs -AR(1) vs -2StageDC vs Hard-DC vs No-DC vs -NoiseFiLM",
    )
    style_placeholder_panel(
        fig.add_subplot(gs[1, 0:4]), "c", "2-Stage PG-DC line-seam suppression",
        "source_data_fig5_c_seam_ratio.csv", "6x seam gradient ratio vs clean_ref (1.142)",
    )
    style_placeholder_panel(
        fig.add_subplot(gs[1, 4:8]), "d", "Model parameter & compute efficiency",
        "source_data_fig5_d_efficiency.csv", "Params (0.73M / ~0.8M / 1.03M / 23.4M) vs 6x F1, VRAM & FPS",
    )
    style_placeholder_panel(
        fig.add_subplot(gs[1, 8:12]), "e", "Calibrated 90% CI coverage & half-width",
        "source_data_fig5_e_ucalib.csv", "raw_roi0 PICP@90% & interval width (1x / 6x)",
    )
    save_figure(fig, out_dir, "fig5_layer2_soma_mechanism_and_efficiency_placeholder")


def build_fig6_placeholder(out_dir: Path) -> None:
    fig = plt.figure(figsize=(DOUBLE_COL_MM * MM_TO_IN, 120.0 * MM_TO_IN))
    gs = gridspec.GridSpec(2, 12, figure=fig, height_ratios=[1.0, 1.0], wspace=0.9, hspace=0.48)

    style_placeholder_panel(
        fig.add_subplot(gs[0, 0:5]), "a", "Prospective 3PM setup & 32-field QC protocol",
        "schematic_only", "1300/1700 nm 3PM EOM sparse scan + H1-H7 hardware checklist\n[STATUS: PENDING_3P_ACQUISITION]",
    )
    style_placeholder_panel(
        fig.add_subplot(gs[0, 5:12]), "b", "Real 3PM noise calibration (SQH + newly acquired)",
        "source_data_fig6_b_3p_noise.csv", "PTC linearity & blind alpha estimation on real 3PM stacks",
    )
    style_placeholder_panel(
        fig.add_subplot(gs[1, 0:5]), "c", "Real 3PM qualitative pseudocolor recovery",
        "source_data_fig6_c_3p_roi_manifest.csv", "Dense High-Power vs Real Sparse Low-Power vs I0 vs Frozen PhysLite-3D",
        dark_microscopy=True,
    )
    style_placeholder_panel(
        fig.add_subplot(gs[1, 5:9]), "d", "Real 3PM single-cell / repeated-stim traces",
        "source_data_fig6_d_3p_traces.csv", "Measured power (mW) & calcium response fidelity",
    )
    style_placeholder_panel(
        fig.add_subplot(gs[1, 9:12]), "e", "Real 3PM quantitative & thermal summary",
        "source_data_fig6_e_3p_metrics.csv", "Measured speedup, power reduction & fidelity metrics",
    )
    save_figure(fig, out_dir, "fig6_layer3_real_3pm_application_placeholder")


# ---------------------------------------------------------------------------
# Empty Header-Locked Source Data & Table CSV Schemas
# ---------------------------------------------------------------------------
SOURCE_DATA_SCHEMAS: Dict[str, List[str]] = {
    "source_data_fig1_c_speedup.csv": [
        "modality", "scanner_type", "H_lines", "T_line_us", "T_frame_ret_ms",
        "ky", "effective_speedup_x", "frame_time_ms", "frame_rate_hz",
    ],
    "source_data_fig1_d_photodamage.csv": [
        "modality", "photon_order_m", "ky", "photon_reduction_D",
        "power_ratio_P_prime_over_P", "thermal_load_reduction_x",
        "nonlinear_photodose_reduction_x",
    ],
    "source_data_fig2_c_minivess_metrics.csv": [
        "dataset", "fold", "volume_id", "arm", "sampling", "seed",
        "psnr_full_db", "psnr_missing_db", "dice_3d", "cldice_3d",
        "skel_recall", "skel_precision", "delta_beta0", "radius_err_um",
    ],
    "source_data_fig2_d_diameter_depth.csv": [
        "dataset", "stratum_type", "stratum_name", "fold", "volume_id", "arm",
        "psnr_missing_db", "cldice_3d", "vessel_cnr_bg", "vessel_cnr_pool",
    ],
    "source_data_fig2_e_fg_uncertainty.csv": [
        "dataset", "fold", "arm", "coverage_level", "fg_selective_risk",
        "fg_random_risk", "fg_trivial_sqrt_mu_risk", "patch_spearman_rho",
        "global_picp90", "fg_picp90", "bg_picp90", "fg_ece",
    ],
    "source_data_fig3_b_symmetric_budget.csv": [
        "photon_reduction", "movie_id", "lab", "budget_mode", "recon_type", "arm",
        "event_f1", "precision", "recall", "fp_per_min_per_cell",
        "onset_lag_ms", "matched_tp_peak_err_pct", "all_ref_peak_err_pct",
    ],
    "source_data_fig3_c_froc.csv": [
        "photon_reduction", "movie_id", "arm", "z_threshold",
        "recall", "fp_per_min_per_cell", "event_f1", "null_f1_p95",
    ],
    "source_data_fig3_d_duration_lag.csv": [
        "photon_reduction", "movie_id", "arm", "duration_stratum",
        "n_ref_events", "recall", "onset_lag_median_ms", "onset_lag_iqr_ms",
    ],
    "source_data_fig3_e_pareto.csv": [
        "modality", "budget_mode", "ky", "photon_reduction_D", "arm",
        "effective_speedup_x", "thermal_reduction_x", "nonlinear_photodose_reduction_x",
        "event_f1_mean", "event_f1_sd", "matched_tp_peak_err_pct",
    ],
    "source_data_fig4_a_traces.csv": [
        "panel_case", "movie_id", "roi_id", "stratum", "photon_reduction",
        "frame_idx", "time_s", "clean_ref_adu", "i0_st_adu", "physlite_adu",
        "clean_ref_dff", "i0_st_dff", "physlite_dff", "ci90_low_dff", "ci90_high_dff",
    ],
    "source_data_fig4_b_six_conditions.csv": [
        "ky", "photon_reduction", "arm", "seed", "movie_id", "lab",
        "event_f1", "precision", "recall", "fp_per_min_per_cell",
        "pearson_r_median", "matched_tp_peak_err_pct", "all_ref_peak_err_pct",
    ],
    "source_data_fig4_c_roi_strata.csv": [
        "ky", "photon_reduction", "quadrant_stratum", "movie_id", "arm",
        "n_rois", "event_f1", "delta_f1_vs_best_analytic",
        "matched_tp_peak_err_pct", "pearson_r_median",
    ],
    "source_data_fig4_d_peak_decomp.csv": [
        "ky", "photon_reduction", "movie_id", "arm", "peak_scope",
        "signed_err_pct_median", "signed_err_pct_q25", "signed_err_pct_q75",
        "abs_err_pct_median",
    ],
    "source_data_fig4_e_cross_lab.csv": [
        "protocol", "photon_reduction", "movie_id", "lab", "indicator",
        "arm", "seed", "event_f1", "pearson_r_median", "fp_per_min_per_cell",
    ],
    "source_data_fig5_a_soma_profile.csv": [
        "movie_id", "pair_id", "distance_um", "arm",
        "intensity_norm", "valley_depth", "unidirectional_crosstalk",
    ],
    "source_data_fig5_b_ablation.csv": [
        "photon_reduction", "ablation_arm", "movie_id",
        "event_f1", "delta_f1_vs_full", "fp_per_min_per_cell",
        "matched_tp_peak_err_pct", "seam_gradient_ratio",
    ],
    "source_data_fig5_c_seam_ratio.csv": [
        "photon_reduction", "movie_id", "arm",
        "seam_gradient_ratio", "obs_row_grad", "missing_row_grad",
    ],
    "source_data_fig5_d_efficiency.csv": [
        "arm", "params_m", "flops_g_per_clip", "peak_vram_gib",
        "cold_fps", "hot_fps", "f1_ky4_1x", "f1_ky4_6x",
    ],
    "source_data_fig5_e_ucalib.csv": [
        "photon_reduction", "movie_id", "arm",
        "picp90_raw_roi0", "half_width_median_dff", "half_width_p90_dff",
        "event_fp_auroc_exploratory",
    ],
    "source_data_fig6_b_3p_noise.csv": [
        "dataset_id", "provenance_status", "mean_adu", "var_adu",
        "alpha_ptc", "alpha_blind", "read_var_blind",
    ],
    "source_data_fig6_d_3p_traces.csv": [
        "dataset_id", "provenance_status", "roi_id", "frame_idx", "time_s",
        "power_dense_mw", "power_sparse_mw", "dense_ref_dff",
        "i0_dff", "physlite_dff",
    ],
    "source_data_fig6_e_3p_metrics.csv": [
        "dataset_id", "provenance_status", "ky", "power_dense_mw",
        "power_sparse_mw", "measured_speedup_x", "measured_thermal_reduction_x",
        "arm", "psnr_db", "pearson_r", "event_f1",
    ],
}

TABLE_SCHEMAS: Dict[str, List[str]] = {
    "table1_datasets_and_photodamage.csv": [
        "layer", "dataset", "modality", "target_or_indicator", "resolution_and_rate",
        "split_protocol", "sparse_and_photon_regime", "effective_acq_speedup_x",
        "thermal_load_reduction_x", "nonlinear_photodose_reduction_x", "status",
    ],
    "table2_main_benchmark_and_efficiency.csv": [
        "arm", "params_m", "vram_gib", "hot_fps",
        "f1_1x_all_mean", "f1_1x_all_sd", "f1_1x_bright_large",
        "f1_6x_all_mean", "f1_6x_all_sd", "f1_6x_dim_small",
        "fp_6x_per_min_per_cell", "matched_tp_peak_err_6x_pct",
        "all_ref_peak_err_6x_pct", "seam_ratio_6x", "picp90_6x",
    ],
}


def write_empty_schemas(out_dir: Path) -> Tuple[int, int]:
    sd_dir = out_dir / "source_data"
    tb_dir = out_dir / "tables"
    sd_dir.mkdir(parents=True, exist_ok=True)
    tb_dir.mkdir(parents=True, exist_ok=True)

    for fname, cols in SOURCE_DATA_SCHEMAS.items():
        path = sd_dir / fname
        if not path.exists():
            with path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(cols)

    for fname, cols in TABLE_SCHEMAS.items():
        path = tb_dir / fname
        if not path.exists():
            with path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(cols)

    return len(SOURCE_DATA_SCHEMAS), len(TABLE_SCHEMAS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Nature Communications R7 figure placeholders & CSV schemas.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("reports/v2/r7_20261230"),
        help="Output root directory for placeholder figures, source_data schemas, and table schemas.",
    )
    args = parser.parse_args()

    apply_natcomm_rcparams()
    build_fig1_placeholder(args.out_dir)
    build_fig2_placeholder(args.out_dir)
    build_fig3_placeholder(args.out_dir)
    build_fig4_placeholder(args.out_dir)
    build_fig5_placeholder(args.out_dir)
    build_fig6_placeholder(args.out_dir)
    n_sd, n_tb = write_empty_schemas(args.out_dir)
    print(f"Generated 6 placeholder figures (PDF+PNG), {n_sd} Source Data CSV schemas, and {n_tb} Table CSV schemas in {args.out_dir}")


if __name__ == "__main__":
    main()
