#!/usr/bin/env python3
"""Build reports/v2/r4_20261223/figures/r4_05_cross_photon_overview.png.

Top: 1x and 6x multi-metric comparison of R4-05 best/last (blind_obs) and the
R4-02 baselines (I0_psis_st, I0_gauss_psis, ad_recon_func s0, lp6x PG-DC).
Bottom: 6x pseudocolor reconstruction frames (R4-05 best, R4-05 last, I0_psis_st,
Dense ref) and single-cell physical dF/F traces for neurofinder.02.01 and 03.00.
Pure CPU read of existing JSON/NPZ; no model inference.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/ssd1/wjb/SPUR-MPM")
REP = ROOT / "reports/v2/r4_20261223"
SSD = Path("/ssd2/wjb/SPUR_MPM_v2_ssd2/r4_runs_20261223").resolve()
FIG = REP / "figures"

ARMS = [
    ("r4_05_best", "R4-05 best", "#1f77b4"),
    ("r4_05_last", "R4-05 last", "#9ecae1"),
    ("I0_psis_st", "I0_psis_st", "#7f7f7f"),
    ("I0_gauss_psis", "I0_gauss", "#bcbd22"),
    ("ad_recon_func_psis_ky4_s0", "AD s0 (1×)", "#ff7f0e"),
    ("lp6x_ad_recon_pg_dc", "LP6x PG-DC", "#d62728"),
]

METRICS = [
    ("event_f1", "Event F1 (higher better)", (0.0, 0.65), "{:.2f}"),
    ("r", "ΔF/F Pearson r (higher better)", (0.0, 1.05), "{:.2f}"),
    ("nrmse", "ΔF/F nRMSE (lower better)", (0.0, 2.60), "{:.2f}"),
    ("near", "|Δr| near-neighbor (lower better)", (0.0, 0.28), "{:.3f}"),
    ("peak", "Peak rel. error (lower better)", (0.0, 2.70), "{:.2f}"),
    ("picp", "PICP@90", (0.0, 1.08), "{:.2f}"),
]


def _eval_means(path: Path) -> dict[float, dict[str, float]]:
    d = json.loads(path.read_text())
    out = {}
    for fac in sorted({float(r["photon_reduction"]) for r in d["rows"]}):
        rs = [r for r in d["rows"] if float(r["photon_reduction"]) == fac]
        m = lambda k: float(np.mean([float(r["metrics"][k]) for r in rs]))  # noqa: E731
        picp = [float(r["roi_picp90"]) for r in rs if r.get("roi_picp90") is not None]
        out[fac] = {
            "event_f1": m("event_f1"), "r": m("dff_pearson_median"),
            "nrmse": m("dff_nrmse_median"), "near": m("delta_r_near_abs"),
            "peak": m("peak_rel_error_mean"),
            "picp": float(np.mean(picp)) if picp else float("nan"),
        }
    return out


def _collect():
    data: dict[str, dict[float, dict[str, float]]] = {}
    data["r4_05_best"] = _eval_means(REP / "r4_05_eval_blind.json")
    data["r4_05_last"] = _eval_means(REP / "r4_05_eval_blind_last.json")
    reeval = json.loads((REP / "r4_02_reeval.json").read_text())["per_arm"]
    for arm in ("I0_psis_st", "I0_gauss_psis", "ad_recon_func_psis_ky4_s0", "lp6x_ad_recon_pg_dc"):
        data[arm] = {}
        for fac_key, fac in (("1x", 1.0), ("6x", 6.0)):
            a = reeval[fac_key][arm]
            data[arm][fac] = {
                "event_f1": a["event_f1"], "r": a["r"], "nrmse": a["nrmse"],
                "near": a["near_abs"], "peak": a["peak_rel_error"],
                "picp": a.get("picp90", float("nan")),
            }
    return data


def _load(p: Path):
    z = np.load(p, allow_pickle=False)
    return {k: z[k] for k in z.files}


def _dff(tr: np.ndarray) -> np.ndarray:
    f0 = float(np.percentile(tr, 20.0))
    return (tr - f0) / max(abs(f0), 1e-4)


def _rolling(x: np.ndarray, w: int = 5) -> np.ndarray:
    k = np.ones(w, dtype=np.float64) / w
    pad = np.pad(x.astype(np.float64), (w // 2, w // 2), mode="edge")
    return np.convolve(pad, k, mode="valid")


def main():
    data = _collect()
    fig = plt.figure(figsize=(17.5, 14.0), constrained_layout=True)
    gs = fig.add_gridspec(4, 6, height_ratios=[1.0, 1.0, 1.08, 1.08], hspace=0.30, wspace=0.38)

    def bar_panel(ax, fac, mk, ml, ylim, fmt, show_xlabels):
        vals = [data[a][fac][mk] for a, _, _ in ARMS]
        cols = [c for _, _, c in ARMS]
        x = np.arange(len(ARMS))
        ax.bar(x, np.where(np.isfinite(vals), vals, 0.0), color=cols, width=0.74)
        ymax = ylim[1]
        for i, v in enumerate(vals):
            if not np.isfinite(v):
                ax.text(x[i], 0.02 * ymax, "n/a", ha="center", va="bottom", fontsize=6.5, rotation=90, color="#555")
                continue
            if v > ymax * 0.985:
                ax.text(x[i], ymax * 0.97, f"{fmt.format(v)}↑", ha="center", va="top",
                        fontsize=6.6, rotation=90, color="#8b0000", fontweight="bold")
            else:
                ax.text(x[i], v + 0.012 * ymax, fmt.format(v), ha="center", va="bottom",
                        fontsize=6.6, rotation=90)
        ax.set_ylim(*ylim)
        ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=5, prune=None))
        ax.tick_params(axis="y", labelsize=7.2)
        ax.set_xticks(x)
        if show_xlabels:
            ax.set_xticklabels([lab for _, lab, _ in ARMS], fontsize=7.0, rotation=42, ha="right", rotation_mode="anchor")
        else:
            ax.set_xticklabels([])
        ax.set_title(ml, fontsize=9.2)
        ax.grid(axis="y", alpha=0.25)

    for c, (mk, ml, ylim, fmt) in enumerate(METRICS):
        bar_panel(fig.add_subplot(gs[0, c]), 1.0, mk, f"1×  {ml}", ylim, fmt, show_xlabels=False)
        bar_panel(fig.add_subplot(gs[1, c]), 6.0, mk, f"6×  {ml}", ylim, fmt, show_xlabels=True)

    preview_map = {
        "R4-05 best": (SSD / "r4_05_eval_previews", "r4_05_mixed_ad_recon_pg_dc"),
        "R4-05 last": (SSD / "r4_05_eval_previews_last", "r4_05_mixed_ad_recon_pg_dc"),
        "I0_psis_st": (SSD / "r4_02_eval_previews", "I0_psis_st"),
        "Dense ref": (SSD / "r4_02_eval_previews", "Dense_self_check"),
    }
    for row_i, (tag, title) in enumerate((("02_01", "neurofinder.02.01"), ("03_00", "neurofinder.03.00"))):
        sub = gs[2 + row_i, :].subgridspec(1, 5, width_ratios=[1, 1, 1, 1, 1.35], wspace=0.07)
        cand = {}
        for lab, (dirp, arm) in preview_map.items():
            p = dirp / f"neurofinder_{tag}__{arm}__f6.npz"
            if p.exists():
                cand[lab] = p
        if not cand:
            continue
        ref_d = _load(cand["Dense ref"]) if "Dense ref" in cand else _load(next(iter(cand.values())))
        ref0 = ref_d["ref_frame"]
        vmin, vmax = float(np.percentile(ref0, 1.0)), float(np.percentile(ref0, 99.5))
        for j, lab in enumerate(("R4-05 best", "R4-05 last", "I0_psis_st")):
            ax = fig.add_subplot(sub[0, j])
            if lab in cand:
                ax.imshow(_load(cand[lab])["pred_frame"], cmap="inferno", vmin=vmin, vmax=vmax)
            else:
                ax.imshow(np.zeros_like(ref0), cmap="inferno", vmin=vmin, vmax=vmax)
            ax.set_title(f"{title} 6× {lab}", fontsize=8.0)
            ax.set_xticks([]); ax.set_yticks([])
        ax = fig.add_subplot(sub[0, 3])
        ax.imshow(ref0, cmap="inferno", vmin=vmin, vmax=vmax)
        ax.set_title(f"{title} 6× Dense ref (peak frame)", fontsize=8.0)
        ax.set_xticks([]); ax.set_yticks([])

        tref = ref_d["trace_phys_ref"]
        f0 = np.percentile(tref, 20.0, axis=1)
        amp = np.percentile(tref, 99.5, axis=1) - f0
        ordk = np.argsort(amp)
        ks = [int(ordk[min(len(ordk) - 1, max(1, len(ordk) - 2))]), int(ordk[0])]
        axt = fig.add_subplot(sub[0, 4])
        tt = np.arange(tref.shape[1])
        for k, col, ls, tagk in zip(ks, ("#222222", "#8c564b"), ("-", "--"), ("bright", "dim")):
            axt.plot(tt, _rolling(_dff(tref[k])), color=col, lw=1.0, ls=ls,
                     label=f"Dense {tagk} (ROI{k})")
        for lab, colr in (("R4-05 best", "#1f77b4"), ("I0_psis_st", "#2ca02c")):
            if lab in cand:
                tp = _load(cand[lab])["trace_phys_pred"]
                for k, ls, tagk in zip(ks, ("-", "--"), ("bright", "dim")):
                    axt.plot(tt, _rolling(_dff(tp[k])), color=colr, lw=0.9, ls=ls,
                             label=f"{lab} {tagk}" if k == ks[0] else None)
        axt.set_xlim(0, min(1600, tref.shape[1]))
        axt.set_xlabel("frame", fontsize=7.5)
        axt.tick_params(labelsize=6.8)
        axt.set_title(f"{title} 6× physical ΔF/F (rolling-5)", fontsize=8.0)
        axt.legend(fontsize=5.4, frameon=False, loc="upper right", ncol=2)
        axt.grid(alpha=0.25)

    fig.suptitle(
        "R4-05 cross-photon overview — single unconditional PG-DC AD-Recon trained on mixed 1×/4×/6×/10× data\n"
        "Top: locked eval, 5 Neurofinder test movies, equal-weight mean, blind_obs noise (↑ = above cap).   "
        "Bottom: 6× frames + single-cell physical ΔF/F (fixed eval previews).",
        fontsize=11.5)
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / "r4_05_cross_photon_overview.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
