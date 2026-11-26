"""Table 2 and Fig. 3 — the quantitative summary, from the run files.

Issue #4 fixes what these may contain: every number comes from a machine-written
CSV or JSON, the unit of replication is the **volume** (four test volumes, one
animal — windows are 758 adjacent crops of the same tissue and are not
independent), and the structure block is labelled *automatic, unverified* because
the reference is a Sato segmentation, not a manual one.

Two protocols exist with trained arms:

* YZ-75 % (`ky=2, kz=2`) — `runs/E026_psras_condition/...`, identity prior;
* Y-75 % (`ky=4, kz=1`)  — `runs/E025_adaptive_dual_prior/...`, identity prior.

The literature-PSF candidate has no trained arm yet (E027's queue is pending); its
floors live in `reports/paper_structure_v1/psf_precheck/` and are reported in the
PSF table, not mixed into Table 2's method rows.

Usage:
    python -m spur_mpm.scripts.paper_figures.table2_and_fig3 \
        --out-tables tables/paper_structure_v1 \
        --out-figures figures/paper_structure_v1
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from spur_mpm.scripts.paper_figures.style import (ERROR_CMAP, apply_style, mm,
                                                  panel_letter, save_figure)

#: (protocol key, title, runs dir, arm label -> run directory suffix, kind)
GROUPS = {
    "YZ75": {
        "title": "YZ-75 %  ($k_y$=2, $k_z$=2)",
        "dir": "runs/E026_psras_condition",
        "tag": "E026_real_yz_k2_kz2_fold0_s0",
        "arms": [
            ("I0", "Interpolation", "I0_test", "floor"),
            ("W0", "W0 (identity kernel)", "W0_full3d_test", "floor"),
            ("ResidualI", "ResidualI", "ResidualI_test", "learned"),
            ("Proposed", "Proposed (P3, identity prior)", "P3_wiener_test", "learned"),
        ],
        "structure": {
            "I0": "I0", "W0": "W0_full3d", "ResidualI": "ResidualI",
            "Proposed": "P3_wiener",
        },
    },
    "Y75": {
        "title": "Y-75 %  ($k_y$=4, $k_z$=1)",
        "dir": "runs/E025_adaptive_dual_prior",
        "tag": "E025_y_k4_fold0_s0",
        "arms": [
            ("I0", "Interpolation", "P2_I0_test", "floor"),
            ("W0", "W0 (identity kernel)", "P2_W0_test", "floor"),
            ("ResidualI", "ResidualI", "residual_test", "learned"),
            ("Proposed", "Proposed (P3, identity prior)", "dual_wiener_test", "learned"),
        ],
        "structure": {
            "I0": "I0", "W0": "W0", "ResidualI": "ResidualI",
            "Proposed": "P3_wiener",
        },
    },
}

METRICS = ["psnr_missing", "e_missing", "mae", "ssim"]


def _rows(path: Path) -> list[dict]:
    with path.open() as fh:
        return list(csv.DictReader(fh))


def _per_volume(path: Path) -> dict[str, dict[str, float]]:
    """Mean over the windows of each volume for every metric we report."""
    rows = _rows(path)
    out: dict[str, dict[str, float]] = {}
    for sid in sorted({r["sample_id"] for r in rows}):
        mine = [r for r in rows if r["sample_id"] == sid]
        vals = {}
        for m in METRICS + ["dice", "cl_dice"]:
            v = [float(r[m]) for r in mine if r.get(m) not in (None, "", "nan")]
            if v:
                vals[m] = float(np.mean(v))
        out[sid] = vals
    return out


def _structure(dirpath: Path) -> dict[str, float]:
    f = dirpath / "structure_summary.json"
    if not f.exists():
        return {}
    m = json.loads(f.read_text())["means"]
    return {k: float(m[k]) for k in ("dice", "cl_dice", "f1", "precision",
                                     "recall")}


def build(groups) -> tuple[list[dict], dict]:
    table, per_protocol = [], {}
    for key, g in groups.items():
        base = Path(g["dir"])
        per_protocol[key] = {}
        for short, label, suffix, kind in g["arms"]:
            csv_path = base / f"{g['tag']}_{suffix}" / "samples.csv"
            if not csv_path.exists():
                table.append({"protocol": key, "arm": label, "state": "NOT_RUN"})
                continue
            vols = _per_volume(csv_path)
            st = _structure(base / f"structure_{g['tag']}_{g['structure'].get(short, short)}")
            rec = {"protocol": key, "arm": label, "kind": kind, "state": "RUN",
                   "n_windows": len(_rows(csv_path)), "n_volumes": len(vols),
                   "volumes": vols, "structure": st}
            for m in METRICS:
                vals = [v[m] for v in vols.values() if m in v]
                rec[f"{m}_mean"] = float(np.mean(vals)) if vals else None
                rec[f"{m}_sd_over_volumes"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
            table.append(rec)
            per_protocol[key][short] = rec
    return table, per_protocol


def write_table(table: list[dict], out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "table2_reconstruction.csv"
    cols = ["protocol", "arm", "kind", "state", "n_windows", "n_volumes",
            "psnr_missing_mean", "psnr_missing_sd_over_volumes",
            "e_missing_mean", "e_missing_sd_over_volumes",
            "mae_mean", "mae_sd_over_volumes", "ssim_mean", "ssim_sd_over_volumes",
            "structure_dice", "structure_cl_dice", "structure_f1"]
    with csv_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in table:
            row = dict(r)
            row["structure_dice"] = r.get("structure", {}).get("dice")
            row["structure_cl_dice"] = r.get("structure", {}).get("cl_dice")
            row["structure_f1"] = r.get("structure", {}).get("f1")
            w.writerow(row)

    md = ["# Table 2 — reconstruction results (automatic, unverified structure)", "",
          "单位：缺失区 PSNR/MAE 为窗口级指标按**卷**平均后再跨卷平均；"
          "SD 是 4 个测试卷之间的离散度（不是动物间方差，本表只有 1 只动物）。"
          "结构列来自整卷 `structure_report`（自动 Sato 参考，非人工 GT）。", "",
          "| 协议 | 方法 | n_vol | PSNR_miss (dB) | MAE_miss | SSIM | Dice | clDice | skelF1 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in table:
        if r["state"] != "RUN":
            md.append(f"| {r['protocol']} | {r['arm']} | – | NOT RUN | – | – | – | – | – |")
            continue
        st = r.get("structure", {})
        md.append("| {} | {} | {} | {:.3f} ± {:.3f} | {:.5f} ± {:.5f} | {:.4f} | {} | {} | {} |".format(
            r["protocol"], r["arm"], r["n_volumes"],
            r["psnr_missing_mean"], r["psnr_missing_sd_over_volumes"] or 0.0,
            r["e_missing_mean"], r["e_missing_sd_over_volumes"] or 0.0,
            r["ssim_mean"],
            f"{st['dice']:.4f}" if st else "–",
            f"{st['cl_dice']:.4f}" if st else "–",
            f"{st['f1']:.4f}" if st else "–"))
    md += ["", "`W0 (identity kernel)` 与 `Interpolation` 逐位相同（恒等核下 Wiener 短路），"
           "列出来是为了说明这一行不是方法对照。"]
    md_path = out / "table2_reconstruction.md"
    md_path.write_text("\n".join(md) + "\n")
    return md_path


def render_fig3(per_protocol: dict, out: Path, dpi: int) -> list[Path]:
    keys = [k for k in GROUPS if k in per_protocol]
    fig = plt.figure(figsize=(mm(183), mm(95)))
    gs = fig.add_gridspec(2, 3, hspace=0.55, wspace=0.38,
                          left=0.07, right=0.985, top=0.86, bottom=0.11)

    def vol_values(key, short, metric):
        rec = per_protocol[key].get(short)
        if not rec:
            return None
        return [v.get(metric, np.nan) for v in rec["volumes"].values()]

    # (a) PSNR_missing per volume ------------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    width = 0.8 / max(1, len(keys))
    for i, key in enumerate(keys):
        for j, short in enumerate(["I0", "ResidualI", "Proposed"]):
            vals = vol_values(key, short, "psnr_missing")
            if not vals:
                continue
            x = j + i * width - 0.4 + width / 2
            ax.scatter(np.full(len(vals), x), vals, s=9, alpha=0.75,
                       color=plt.cm.viridis(i / max(1, len(keys) - 1)),
                       edgecolor="none")
            ax.plot([x - width * 0.3, x + width * 0.3],
                    [np.mean(vals)] * 2, color="black", lw=1.0)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Interp.", "ResidualI", "Proposed"], fontsize=7)
    ax.set_ylabel("PSNR$_{missing}$ (dB)")
    ax.set_title("per-volume values, bar = mean", fontsize=7)
    for i, key in enumerate(keys):
        ax.scatter([], [], color=plt.cm.viridis(i / max(1, len(keys) - 1)),
                   label=key, s=10)
    ax.legend(fontsize=6, frameon=False, loc="lower right")
    panel_letter(ax, "a")

    # (b) delta PSNR / MAE vs interpolation, per protocol ------------------------
    ax = fig.add_subplot(gs[0, 1])
    labels, d_psnr, d_mae = [], [], []
    for key in keys:
        base = per_protocol[key].get("I0")
        if not base:
            continue
        for short, name in (("ResidualI", "ResidualI"), ("Proposed", "Proposed")):
            rec = per_protocol[key].get(short)
            if not rec:
                continue
            labels.append(f"{name}\n{key}")
            d_psnr.append(rec["psnr_missing_mean"] - base["psnr_missing_mean"])
            # Relative reduction, because a 1.4 dB gain and a 0.006 MAE gain are
            # not comparable on one axis and the MAE bar was invisible at the
            # PSNR scale.
            d_mae.append(100.0 * (base["e_missing_mean"] - rec["e_missing_mean"])
                         / base["e_missing_mean"])
    x = np.arange(len(labels))
    ax.bar(x - 0.18, d_psnr, width=0.35, color="#b5179e", label="ΔPSNR$_{miss}$ (dB)")
    ax.bar(x + 0.18, d_mae, width=0.35, color="#555555",
           label="ΔMAE$_{miss}$ (% lower)")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6)
    ax.set_title("vs interpolation (same protocol)", fontsize=7)
    ax.legend(fontsize=6, frameon=False)
    panel_letter(ax, "b")

    # (c) structure: whole-volume Dice / clDice (automatic) ----------------------
    ax = fig.add_subplot(gs[0, 2])
    xs, ys, cs, ls = [], [], [], []
    for i, key in enumerate(keys):
        for j, short in enumerate(["I0", "ResidualI", "Proposed"]):
            rec = per_protocol[key].get(short)
            if not rec or not rec.get("structure"):
                continue
            xs.append(i * 3 + j)
            ys.append(rec["structure"]["dice"])
            cs.append(rec["structure"]["cl_dice"])
            ls.append(f"{short[:4]}\n{key}")
    ax.bar(np.array(xs) - 0.18, ys, width=0.35, color="#7b2cbf", label="Dice")
    ax.bar(np.array(xs) + 0.18, cs, width=0.35, color="#c77dff", label="clDice")
    ax.set_xticks(xs)
    ax.set_xticklabels(ls, fontsize=5.5)
    ax.tick_params(axis="x", pad=1)
    ax.set_ylim(0, 1)
    ax.set_title("whole-volume structure\n(automatic, unverified)", fontsize=7)
    ax.legend(fontsize=6, frameon=False)
    panel_letter(ax, "c")

    # (d) depth profile of the missing-region error, YZ-75 % --------------------
    ax = fig.add_subplot(gs[1, 0:2])
    for short, color in (("I0", "#888888"), ("ResidualI", "#3a86ff"),
                         ("Proposed", "#b5179e")):
        rec = per_protocol.get("YZ75", {}).get(short)
        if not rec:
            continue
        # Recomputed from the CSVs: query_z -> depth in um, 200 um bands.
        ax.plot(rec.get("_depth_mid", []), rec.get("_depth_psnr", []),
                marker="o", ms=3, lw=1.2, color=color, label=short)
    ax.set_xlabel("depth (µm)")
    ax.set_ylabel("PSNR$_{missing}$ (dB)")
    ax.set_title("YZ-75 %: depth profile (4 volumes pooled)", fontsize=7)
    ax.legend(fontsize=6, frameon=False)
    panel_letter(ax, "d")

    # (e) coverage: how much of the depth is scorable ---------------------------
    ax = fig.add_subplot(gs[1, 2])
    for i, key in enumerate(keys):
        rec = per_protocol[key].get("I0")
        if not rec:
            continue
        ax.bar(i, rec["n_volumes"], color="#cccccc", width=0.5)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(keys, fontsize=7)
    ax.set_ylabel("test volumes")
    ax.set_title("n = 1 animal", fontsize=7)
    panel_letter(ax, "e")

    fig.suptitle("E027 Fig. 3 — quantitative reconstruction over four test volumes "
                 "of one animal (windows are not independent n)", fontsize=8, y=0.985)
    return save_figure(fig, out / "fig3_quantitative", dpi_print=dpi)


def add_depth_profiles(per_protocol: dict, groups) -> None:
    """Per-depth-band PSNR_missing, pooled over volumes, for Fig. 3d."""
    for key, g in groups.items():
        base = Path(g["dir"])
        csv_path = base / f"{g['tag']}_{g['arms'][0][2]}" / "samples.csv"
        if not csv_path.exists():
            continue
        rows = _rows(csv_path)
        z = np.array([float(r["query_z"]) for r in rows])
        bands = np.arange(0, 1200 + 1, 200)
        for short, label, suffix, kind in g["arms"]:
            path = base / f"{g['tag']}_{suffix}" / "samples.csv"
            if not path.exists():
                continue
            rr = _rows(path)
            ps = np.array([float(r["psnr_missing"]) if r.get("psnr_missing")
                           not in (None, "", "nan") else np.nan for r in rr])
            mids, vals = [], []
            for lo, hi in zip(bands[:-1], bands[1:]):
                sel = (z * 5.0 >= lo) & (z * 5.0 < hi)
                if sel.any():
                    mids.append((lo + hi) / 2)
                    vals.append(float(np.nanmean(ps[sel])))
            if short in per_protocol.get(key, {}):
                per_protocol[key][short]["_depth_mid"] = mids
                per_protocol[key][short]["_depth_psnr"] = vals


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-tables", type=Path,
                    default=Path("tables/paper_structure_v1"))
    ap.add_argument("--out-figures", type=Path,
                    default=Path("figures/paper_structure_v1"))
    ap.add_argument("--dpi", type=int, default=400)
    a = ap.parse_args()
    apply_style(7.5)
    table, per_protocol = build(GROUPS)
    add_depth_profiles(per_protocol, GROUPS)
    md = write_table(table, a.out_tables)
    figs = render_fig3(per_protocol, a.out_figures, a.dpi)
    print(md)
    for f in figs:
        print(f)


if __name__ == "__main__":
    main()
