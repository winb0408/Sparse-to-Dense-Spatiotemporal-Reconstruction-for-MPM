"""Render the four Wave 1 Neurofinder summary figures from the saved report.

Figures use one consistent semantic palette and fixed canonical arm ordering so
missing/pending runs render as unmistakable hatched placeholder slots instead of
silently disappearing or shifting bar colors.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from spur_mpm.v2.isolation import assert_v2_writable_path, v2_paths

CANONICAL_ARMS: tuple[str, ...] = (
    "SPARC_oracle_anchor",
    "I0_static",
    "I0_psis_st",
    "I0_gauss_static",
    "I0_gauss_psis",
    "iris_static_ky4",
    "unet3d_l1_static_ky4",
    "unet3d_l1_psis_ky4",
    "ad_recon_func_static_ky4",
    "ad_recon_func_psis_ky4",
    "no_funcloss",
    "no_anat_gate",
    "no_anchor",
    "hard_dc",
    "no_dc",
    "lp6x_unet3d_l1_psis",
    "lp6x_ad_recon_pg_dc",
    "lp6x_ad_recon_hard_dc",
    "lp6x_ad_recon_no_dc",
)

NEURAL_ARMS: tuple[str, ...] = tuple(
    a for a in CANONICAL_ARMS
    if a not in {"SPARC_oracle_anchor", "I0_static", "I0_psis_st", "I0_gauss_static", "I0_gauss_psis"}
)

SHORT_LABELS: dict[str, str] = {
    "SPARC_oracle_anchor": "Dense Ref",
    "I0_static": "I0 (static)",
    "I0_psis_st": "I0 (PSIS-ST)",
    "I0_gauss_static": "I0+G (stat)",
    "I0_gauss_psis": "I0+G (PSIS)",
    "iris_static_ky4": "IRIS (stat)",
    "unet3d_l1_static_ky4": "UNet3D (stat)",
    "unet3d_l1_psis_ky4": "UNet3D (PSIS)",
    "ad_recon_func_static_ky4": "AD-Recon (stat)",
    "ad_recon_func_psis_ky4": "AD-Recon (PSIS)",
    "no_funcloss": "w/o FuncLoss",
    "no_anat_gate": "w/o AnatGate",
    "no_anchor": "w/o Anchor",
    "hard_dc": "Hard-DC",
    "no_dc": "No-DC",
    "lp6x_unet3d_l1_psis": "LP6x UNet3D",
    "lp6x_ad_recon_pg_dc": "LP6x PG-DC",
    "lp6x_ad_recon_hard_dc": "LP6x Hard-DC",
    "lp6x_ad_recon_no_dc": "LP6x No-DC",
}


def _arm_color(arm: str) -> str:
    if arm == "SPARC_oracle_anchor":
        return "#667085"
    if arm in {"I0_static", "I0_psis_st"}:
        return "#94A3B8"
    if arm in {"I0_gauss_static", "I0_gauss_psis"}:
        return "#2a78d6"
    if arm in {"iris_static_ky4", "unet3d_l1_static_ky4", "unet3d_l1_psis_ky4"}:
        return "#00632a"
    if arm in {"ad_recon_func_static_ky4", "ad_recon_func_psis_ky4"}:
        return "#eb6834"
    if arm in {"no_funcloss", "no_anat_gate", "no_anchor", "hard_dc", "no_dc"}:
        return "#9e3875"
    return "#6250d6"


def _rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    return list(payload.get("rows", []))


def _save(fig: plt.Figure, out: Path) -> None:
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _status_subtitle(payload: dict[str, Any]) -> str:
    factors_eval = [float(f) for f in payload.get("evaluated_factors", payload.get("photon_factors", []))]
    if not payload.get("is_preliminary") and len(factors_eval) < 4:
        return f"Protocol S1 · Full-length 1× subset ({len(factors_eval)}/4 factors; hatched = pending)"
    if not payload.get("is_preliminary"):
        return "Protocol S1 · Complete Wave 1 (16/16 runs)"
    done = payload.get("completed_runs_count", "?")
    total = payload.get("total_planned_runs", 16)
    mf = payload.get("max_frames")
    mf_s = f", first {mf} frames/pkg" if mf else ""
    return f"Protocol S1 · Preliminary ({done}/{total} completed runs{mf_s}; hatched = pending)"


def _draw_bar_with_placeholders(
    ax: plt.Axes,
    arms: tuple[str, ...],
    values: list[float],
    *,
    ylabel: str,
    title: str,
    ylim: tuple[float, float] | None = None,
    fmt: str = "{:.2f}",
    group_splits: tuple[float, ...] = (4.5, 9.5, 14.5),
) -> None:
    x = np.arange(len(arms), dtype=float)
    finite_vals = [v for v in values if np.isfinite(v)]
    if ylim is not None:
        y_lo, y_hi = ylim
    else:
        y_lo = min(0.0, min(finite_vals, default=0.0) * 1.18)
        y_hi = max(max(finite_vals, default=1.0) * 1.18, 0.2)
    ph_height = (y_hi - y_lo) * 0.22

    for i, (arm, val) in enumerate(zip(arms, values)):
        if np.isfinite(val):
            ax.bar(x[i], val, color=_arm_color(arm), width=0.68, edgecolor="#1F2937", linewidth=0.4, zorder=3)
            ax.text(
                x[i],
                val + (y_hi - y_lo) * 0.018,
                fmt.format(val),
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#111827",
            )
        else:
            ax.bar(
                x[i],
                ph_height,
                bottom=y_lo,
                color="#F1F5F9",
                edgecolor="#94A3B8",
                linestyle="--",
                linewidth=0.9,
                hatch="///",
                width=0.68,
                zorder=3,
            )
            ax.text(
                x[i],
                y_lo + ph_height * 0.5,
                "pending",
                ha="center",
                va="center",
                rotation=90,
                fontsize=7.0,
                color="#64748B",
                fontweight="bold",
                zorder=4,
            )

    for sp in group_splits:
        if 0 < sp < len(arms) - 1:
            ax.axvline(sp, color="#CBD5E1", linestyle=":", linewidth=1.0, zorder=1)

    ax.set_xticks(x, [SHORT_LABELS.get(a, a) for a in arms], rotation=35, ha="right", fontsize=8.0)
    ax.set_ylabel(ylabel, fontsize=9.0)
    ax.set_title(title, fontsize=10.0, pad=6)
    ax.set_ylim(y_lo, y_hi)
    ax.grid(axis="y", alpha=0.22, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)


def _find_preview(rows: list[dict[str, Any]], arm_priority: tuple[str, ...], factor: float = 1.0) -> Path | None:
    for arm in arm_priority:
        for r in rows:
            if r.get("arm") == arm and abs(float(r.get("photon_reduction", 1.0)) - factor) < 1e-6:
                p = r.get("preview_path")
                if p and Path(p).exists():
                    return Path(p)
    return None


def main(argv: list[str] | None = None) -> int:
    paths = v2_paths()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=paths["reports"] / "phase2_neurofinder_results.json")
    p.add_argument("--out-dir", type=Path, default=paths["figures"] / "phase2_neurofinder")
    args = p.parse_args(argv)
    out = assert_v2_writable_path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = json.loads(args.results.read_text(encoding="utf-8"))
    rows = _rows(payload)
    if not rows:
        raise RuntimeError("No evaluation rows available; run eval_neurofinder_phase2.py first")

    subtitle = _status_subtitle(payload)
    rows_f1 = [r for r in rows if abs(float(r.get("photon_reduction", 1.0)) - 1.0) < 1e-6]

    # ------------------------------------------------------------------
    # Fig 1: Spatial activation peak frame + residual + 19-arm CNR_spat_pool
    # ------------------------------------------------------------------
    p_main_f1 = _find_preview(rows, ("ad_recon_func_psis_ky4",), factor=1.0)
    fig = plt.figure(figsize=(13.2, 7.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0])
    if p_main_f1 is not None:
        data = np.load(p_main_f1)
        ref_f, pred_f = data["ref_frame"], data["pred_frame"]
        resid_f = np.abs(pred_f - ref_f)
        vmin, vmax = np.percentile(ref_f, [2, 99.6])
        rmax = max(float(np.percentile(resid_f, 99.5)), 1e-4)
        ax0, ax1, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])
        im0 = ax0.imshow(ref_f, cmap="inferno", vmin=vmin, vmax=vmax)
        ax0.set_title("Dense Ref · peak activation frame", fontsize=9.5)
        ax1.imshow(pred_f, cmap="inferno", vmin=vmin, vmax=vmax)
        ax1.set_title("AD-Recon-Func (PSIS) · same frame", fontsize=9.5)
        im2 = ax2.imshow(resid_f, cmap="magma", vmin=0.0, vmax=rmax)
        ax2.set_title("|Pred - Ref| residual map", fontsize=9.5)
        if "roi_masks" in data:
            roi_union = np.any(data["roi_masks"] > 0, axis=0)
            for ax_img in (ax0, ax1):
                ax_img.contour(roi_union, levels=[0.5], colors="#38BDF8", linewidths=0.7, alpha=0.85)
        for ax_img in (ax0, ax1, ax2):
            ax_img.set_axis_off()
        fig.colorbar(im0, ax=[ax0, ax1], fraction=0.025, pad=0.02, label="Norm. fluorescence")
        fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.03, label="|Error|")
    ax_bar = fig.add_subplot(gs[1, :])
    cnr_vals = [
        float(np.nanmedian([r["cnr"]["all"]["cnr_spat_pool"]["median"] for r in rows_f1 if r["arm"] == a]))
        if any(r["arm"] == a for r in rows_f1) else float("nan")
        for a in CANONICAL_ARMS
    ]
    _draw_bar_with_placeholders(
        ax_bar,
        CANONICAL_ARMS,
        cnr_vals,
        ylabel="CNR_spat_pool (median)",
        title="Reference-anchored spatial CNR across all 19 Wave 1 arms (factor = 1×)",
    )
    legend_handles = [
        Patch(facecolor="#667085", label="Dense Ref"),
        Patch(facecolor="#2a78d6", label="I0 / I0+Gauss"),
        Patch(facecolor="#00632a", label="IRIS / UNet3D-L1"),
        Patch(facecolor="#eb6834", label="AD-Recon-Func"),
        Patch(facecolor="#9e3875", label="Ablations"),
        Patch(facecolor="#6250d6", label="Low-photon 6×"),
        Patch(facecolor="#F1F5F9", edgecolor="#94A3B8", hatch="///", linestyle="--", label="Pending run"),
    ]
    ax_bar.legend(handles=legend_handles, ncol=7, frameon=False, fontsize=7.6, loc="upper right")
    fig.suptitle(f"Fig 1 · Neurofinder Spatial Activation & Reference-Anchored CNR\n{subtitle}", fontsize=11.5)
    _save(fig, out / "fig1_spatial_cnr.png")

    # ------------------------------------------------------------------
    # Fig 2: ROI ΔF/F waveforms + Ref/Pred correlation matrices + Event F1
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(13.2, 7.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0], width_ratios=[1.45, 0.85, 0.85])
    if p_main_f1 is not None:
        data = np.load(p_main_f1)
        pred_tr, ref_tr = data["traces_pred"], data["traces_ref"]
        ax_tr = fig.add_subplot(gs[0, 0])
        n_show = min(5, pred_tr.shape[0])
        # Preview archives store normalized fluorescence without the detector offset.
        # Label the traces in their saved domain; Event F1 uses physical ΔF/F.
        offset_step = max(
            (float(np.percentile(trace, 99.5) - np.percentile(trace, 5)) * 1.15 for trace in ref_tr[:n_show]),
            default=0.0,
        )
        offset_step = max(offset_step, 0.5)
        for i in range(n_show):
            base = i * offset_step - float(np.median(ref_tr[i]))
            ax_tr.plot(ref_tr[i] + base, color="#475569", linewidth=1.2, alpha=0.85, label="Dense Ref" if i == 0 else None)
            ax_tr.plot(pred_tr[i] + base, color="#eb6834", linewidth=1.0, alpha=0.9, label="AD-Recon (PSIS)" if i == 0 else None)
            ax_tr.text(-2, i * offset_step, f"ROI {i+1}", ha="right", va="center", fontsize=7.5, color="#334155")
        ax_tr.set_title("Curated ROI fluorescence traces", fontsize=9.5)
        ax_tr.set_xlabel("Frame")
        ax_tr.set_ylabel("Normalized fluorescence (offset)")
        ax_tr.legend(frameon=False, fontsize=8.0, loc="upper right")
        ax_tr.grid(alpha=0.2)
        ax_tr.spines[["top", "right"]].set_visible(False)

        ax_cr = fig.add_subplot(gs[0, 1])
        ax_cp = fig.add_subplot(gs[0, 2])
        c_ref = np.nan_to_num(np.corrcoef(ref_tr), nan=0.0)
        c_pred = np.nan_to_num(np.corrcoef(pred_tr), nan=0.0)
        ax_cr.imshow(c_ref, cmap="coolwarm", vmin=-1, vmax=1)
        ax_cr.set_title("Ref ROI corr matrix", fontsize=9.5)
        im_c = ax_cp.imshow(c_pred, cmap="coolwarm", vmin=-1, vmax=1)
        ax_cp.set_title("AD-Recon ROI corr matrix", fontsize=9.5)
        for ax_c in (ax_cr, ax_cp):
            ax_c.set_xlabel("ROI")
            ax_c.set_ylabel("ROI")
        fig.colorbar(im_c, ax=[ax_cr, ax_cp], fraction=0.035, pad=0.03, label="Pearson r")

    ax_f1 = fig.add_subplot(gs[1, :])
    f1_vals = [
        float(np.nanmean([r["metrics"].get("event_f1", np.nan) for r in rows_f1 if r["arm"] == a]))
        if any(r["arm"] == a for r in rows_f1) else float("nan")
        for a in CANONICAL_ARMS
    ]
    _draw_bar_with_placeholders(
        ax_f1,
        CANONICAL_ARMS,
        f1_vals,
        ylabel="Event F1 (±250 ms)",
        title="Single-neuron transient detection Event F1 across all 19 Wave 1 arms (factor = 1×)",
        ylim=(0.0, 1.08),
    )
    fig.suptitle(f"Fig 2 · Single-Cell Functional Fidelity & Anti-Bleed Structure\n{subtitle}", fontsize=11.5)
    _save(fig, out / "fig2_functional_fidelity.png")

    # ------------------------------------------------------------------
    # Fig 3: Low-photon stress sweep (1x, 4x, 6x, 10x) + factor=6x frame preview
    # ------------------------------------------------------------------
    track_b_plot_arms = (
        "I0_gauss_psis",
        "I0_psis_st",
        "ad_recon_func_psis_ky4",
        "lp6x_unet3d_l1_psis",
        "lp6x_ad_recon_pg_dc",
        "lp6x_ad_recon_hard_dc",
        "lp6x_ad_recon_no_dc",
    )
    fig = plt.figure(figsize=(13.0, 5.2), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0])
    ax_lp = fig.add_subplot(gs[0, 0])
    factors_all = sorted({float(r["photon_reduction"]) for r in rows})
    pending_lp: list[str] = []
    linestyles = {
        "SPARC_oracle_anchor": ":",
        "I0_gauss_psis": "--",
        "I0_psis_st": "-.",
        "ad_recon_func_psis_ky4": "-",
        "lp6x_unet3d_l1_psis": "-",
        "lp6x_ad_recon_pg_dc": "-",
        "lp6x_ad_recon_hard_dc": "--",
        "lp6x_ad_recon_no_dc": ":",
    }
    for arm in track_b_plot_arms:
        arm_rows = [r for r in rows if r["arm"] == arm]
        if not arm_rows:
            pending_lp.append(SHORT_LABELS.get(arm, arm))
            continue
        fs = sorted({float(r["photon_reduction"]) for r in arm_rows})
        ys = [
            float(np.nanmedian([r["cnr"]["all"]["cnr_gt_err"]["median"] for r in arm_rows if abs(float(r["photon_reduction"]) - f) < 1e-6]))
            for f in fs
        ]
        ax_lp.plot(
            fs,
            ys,
            marker="o",
            linewidth=2.0,
            linestyle=linestyles.get(arm, "-"),
            color=_arm_color(arm),
            label=SHORT_LABELS.get(arm, arm),
        )
    ax_lp.set_xlabel("Photon reduction factor (×)")
    ax_lp.set_ylabel("GT-error CNR (median)")
    ax_lp.set_title("Low-photon stress (1× → 10×) · excludes exact-reference oracle", fontsize=10.0)
    ax_lp.set_xticks(factors_all)
    ax_lp.grid(alpha=0.22)
    ax_lp.spines[["top", "right"]].set_visible(False)
    ax_lp.legend(frameon=False, fontsize=8.0, loc="best")
    if pending_lp:
        ax_lp.text(
            0.02,
            0.04,
            "Pending Track B runs (placeholder):\n  " + ", ".join(pending_lp),
            transform=ax_lp.transAxes,
            fontsize=8.0,
            color="#64748B",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#94A3B8", linestyle="--"),
        )

    sub_gs = gs[0, 1].subgridspec(2, 2)
    p_f6_gauss = _find_preview(rows, ("I0_gauss_psis",), factor=6.0)
    p_f6_ad = _find_preview(rows, ("lp6x_ad_recon_pg_dc",), factor=6.0)
    p_f6_unet = _find_preview(rows, ("lp6x_unet3d_l1_psis",), factor=6.0)
    p_f6_ref = _find_preview(rows, ("SPARC_oracle_anchor",), factor=6.0)
    ref_source = p_f6_ref or p_f6_gauss or p_f6_unet or p_f6_ad
    panels = [
        ("Dense Ref (clean)", ref_source, "ref_frame"),
        ("I0+Gauss (6× low-photon)", p_f6_gauss, "pred_frame"),
        ("LP6x UNet3D-L1 (6×)", p_f6_unet, "pred_frame"),
        ("LP6x AD-Recon PG-DC (6×)", p_f6_ad, "pred_frame"),
    ]
    if ref_source is not None:
        with np.load(ref_source) as data:
            vmin, vmax = np.percentile(data["ref_frame"], [2, 99.6])
    for idx_p, (ptitle, path, key) in enumerate(panels):
        ax_s = fig.add_subplot(sub_gs[idx_p // 2, idx_p % 2])
        ax_s.set_title(ptitle, fontsize=8.5)
        if path is not None:
            with np.load(path) as data:
                ax_s.imshow(data[key], cmap="inferno", vmin=vmin, vmax=vmax)
            ax_s.set_axis_off()
        else:
            ax_s.set_facecolor("#F1F5F9")
            ax_s.text(0.5, 0.5, "Preview unavailable", ha="center", va="center", fontsize=8.0, color="#64748B")
            ax_s.set_xticks([])
            ax_s.set_yticks([])
    fig.suptitle(f"Fig 3 · Low-Photon Physical Closure & PG-DC Stress Sweep\n{subtitle}", fontsize=11.5)
    _save(fig, out / "fig3_low_photon_pgdc.png")

    # ------------------------------------------------------------------
    # Fig 4: ROI ΔF/F PICP@90% conformal coverage across all 14 neural arms
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11.8, 4.4), constrained_layout=True)
    picp_vals = []
    for arm in NEURAL_ARMS:
        vals_a = [float(r["roi_picp90"]) for r in rows_f1 if r["arm"] == arm and r.get("roi_picp90") is not None]
        picp_vals.append(float(np.nanmean(vals_a)) if vals_a else float("nan"))
    ax.axhspan(0.86, 0.94, color="#DCFCE7", alpha=0.65, zorder=0, label="Gate-3 target band [86%, 94%]")
    ax.axhline(0.90, color="#15803D", linestyle="--", linewidth=1.3, zorder=2, label="Nominal 90% coverage")
    _draw_bar_with_placeholders(
        ax,
        NEURAL_ARMS,
        picp_vals,
        ylabel="ROI ΔF/F PICP@90%",
        title="Split-Conformal ROI ΔF/F(t) 90% coverage across all 14 Wave 1 neural arms",
        ylim=(0.0, 1.08),
        fmt="{:.3f}",
        group_splits=(4.5, 9.5),
    )
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.suptitle(f"Fig 4 · Uncertainty Calibration (ROI ΔF/F Conformal Coverage)\n{subtitle}", fontsize=11.5)
    _save(fig, out / "fig4_ucalib_coverage.png")

    print(f"Wrote four figures to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
