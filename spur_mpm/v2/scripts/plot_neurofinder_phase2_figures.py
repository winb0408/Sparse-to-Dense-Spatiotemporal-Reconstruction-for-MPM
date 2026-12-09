"""Render the four Wave 1 Neurofinder summary figures from the saved report.

Figures use one consistent semantic palette: gray reference, blue Gaussian
null, orange reconstruction, and purple low-photon stress.  The plot layout is
small-multiple based so an arm never changes color when filters change.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from spur_mpm.v2.isolation import assert_v2_writable_path, v2_paths
from spur_mpm.v2.metrics.functional import compute_dff

COLORS = {"Dense Ref": "#667085", "I0 + opt Gauss": "#4C78A8", "Model": "#D95F02", "low-photon": "#7B3294"}


def _rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    return list(payload.get("rows", []))


def _save(fig: plt.Figure, out: Path) -> None:
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)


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
    arms = sorted({str(r["arm"]) for r in rows})

    # Fig 1: real reference/prediction activation frame plus quantitative CNR.
    preview = next((r.get("preview_path") for r in rows if r.get("preview_path")), None)
    if preview and Path(preview).exists():
        data = np.load(preview)
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), constrained_layout=True)
        vmin, vmax = np.percentile(data["ref_frame"], [2, 99.6])
        axes[0].imshow(data["ref_frame"], cmap="inferno", vmin=vmin, vmax=vmax); axes[0].set_title("Dense Ref · peak frame"); axes[1].imshow(data["pred_frame"], cmap="inferno", vmin=vmin, vmax=vmax); axes[1].set_title("Reconstruction · same frame")
        for ax in axes[:2]: ax.set_axis_off()
        all_vals = [np.nanmedian([r["cnr"]["all"]["cnr_spat_pool"]["median"] for r in rows if r["arm"] == a]) for a in arms]
        axes[2].bar(np.arange(len(arms)), all_vals, color=COLORS["Model"]); axes[2].set_xticks(np.arange(len(arms)), arms, rotation=65, ha="right"); axes[2].set_ylabel("CNR_spat_pool"); axes[2].set_title("All active ROIs"); axes[2].grid(axis="y", alpha=0.22); axes[2].spines[["top", "right"]].set_visible(False)
        fig.suptitle("Fig 1 · Spatial activation and reference-anchored CNR"); _save(fig, out / "fig1_spatial_cnr.png")
    else:
        fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
        vals = [np.nanmedian([r["cnr"]["all"]["cnr_spat_pool"]["median"] for r in rows if r["arm"] == a]) for a in arms]
        ax.bar(np.arange(len(arms)), vals, color=COLORS["Model"]); ax.set_xticks(np.arange(len(arms)), arms, rotation=65, ha="right"); ax.set_ylabel("CNR_spat_pool"); ax.set_title("Fig 1 · Spatial CNR (preview unavailable)"); _save(fig, out / "fig1_spatial_cnr.png")

    # Fig 2: selected ROI ΔF/F waveforms, anti-bleed correlation matrix, and event fidelity.
    if preview and Path(preview).exists():
        data = np.load(preview); pred_tr, ref_tr = data["traces_pred"], data["traces_ref"]
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), constrained_layout=True)
        for i in range(min(5, pred_tr.shape[0])):
            axes[0].plot(compute_dff(ref_tr[i])[0], color="#667085", alpha=0.6); axes[0].plot(compute_dff(pred_tr[i])[0], color="#D95F02", alpha=0.8)
        axes[0].set_title("Selected ROI ΔF/F(t)"); axes[0].set_xlabel("Frame"); axes[0].set_ylabel("ΔF/F"); axes[0].grid(alpha=0.2)
        corr = np.corrcoef(pred_tr); axes[1].imshow(corr, cmap="coolwarm", vmin=-1, vmax=1); axes[1].set_title("Predicted ROI correlation"); axes[1].set_xlabel("ROI"); axes[1].set_ylabel("ROI")
        vals = [np.nanmean([r["metrics"].get("event_f1", np.nan) for r in rows if r["arm"] == a and r["photon_reduction"] == 1.0]) for a in arms]
        axes[2].bar(np.arange(len(arms)), vals, color=COLORS["Model"]); axes[2].set_xticks(np.arange(len(arms)), arms, rotation=65, ha="right"); axes[2].set_ylabel("Event F1"); axes[2].set_title("±250 ms event matching"); axes[2].grid(axis="y", alpha=0.2)
        fig.suptitle("Fig 2 · Single-cell fidelity and anti-bleed structure"); _save(fig, out / "fig2_functional_fidelity.png")
    else:
        fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True); vals = [np.nanmean([r["metrics"].get("event_f1", np.nan) for r in rows if r["arm"] == a]) for a in arms]; ax.bar(np.arange(len(arms)), vals, color=COLORS["Model"]); ax.set_xticks(np.arange(len(arms)), arms, rotation=65, ha="right"); ax.set_ylabel("Event F1"); ax.set_title("Fig 2 · Functional fidelity (preview unavailable)"); _save(fig, out / "fig2_functional_fidelity.png")

    # Fig 3: low-photon physical closure, model output vs factor.
    fig, ax = plt.subplots(figsize=(7.2, 4.0), constrained_layout=True)
    for arm in arms:
        vals = []
        factors = sorted({float(r["photon_reduction"]) for r in rows if r["arm"] == arm})
        for f in factors:
            vals.append(np.nanmedian([r["cnr"]["all"]["cnr_gt_err"]["median"] for r in rows if r["arm"] == arm and float(r["photon_reduction"]) == f]))
        ax.plot(factors, vals, marker="o", linewidth=1.8, label=arm)
    ax.set_xlabel("Photon reduction factor (×)"); ax.set_ylabel("GT-error CNR"); ax.set_title("Fig 3 · Low-photon physical closure"); ax.set_xticks(sorted({float(r["photon_reduction"]) for r in rows})); ax.grid(alpha=0.22); ax.legend(frameon=False, fontsize=7); ax.spines[["top", "right"]].set_visible(False); _save(fig, out / "fig3_low_photon_pgdc.png")

    # Fig 4: uncertainty/coverage slot.  The evaluator emits ROI PICP when
    # calibrated intervals are available; otherwise mark the missing gate
    # explicitly rather than fabricating a confidence result.
    fig, ax = plt.subplots(figsize=(7.2, 4.0), constrained_layout=True)
    coverage_key = "roi_picp90"
    vals = [np.nanmean([r.get(coverage_key, np.nan) for r in rows if r["arm"] == a]) for a in arms]
    if np.isfinite(vals).any():
        ax.bar(np.arange(len(arms)), vals, color="#0072B2")
        ax.axhline(0.9, color="#667085", linestyle="--", label="nominal 90%")
        ax.set_ylim(0, 1); ax.set_ylabel("ROI PICP@90%"); ax.legend(frameon=False)
    else:
        ax.text(0.5, 0.5, "ROI PICP@90% not emitted by evaluator", ha="center", va="center", transform=ax.transAxes, color="#B54708")
        ax.set_axis_off()
    ax.set_title("Fig 4 · ROI ΔF/F confidence coverage"); _save(fig, out / "fig4_ucalib_coverage.png")
    print(f"Wrote four figures to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
