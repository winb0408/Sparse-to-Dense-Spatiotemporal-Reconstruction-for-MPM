"""CPU-only consistency tests for R6 figures and their source_data exports.

Verifies:
* the plot module imports without torch/cuda;
* every PNG/PDF pair exists, is non-empty and matches the 300 DPI canvas;
* every source_data CSV has real rows (including supp2_C_timing.csv);
* exported numbers agree with the frozen eval JSONs / Stage 1 & 3 CSVs;
* border_p1 bridge rows never enter main-text source_data CSVs;
* fig2_B / fig2_C / fig2_D all use the dev-locked tier4_dev_per_arm_per_snr primary;
* fig1_B uses 3 distinct real pass1 old-formula diagnostic values;
* supp1_C gate totals == 93 (90 pass + 3 intentional old-formula fails);
* fig3_C red profile line intersects both real 04.00 ROI 136/137 masks;
* fig4_D matches the true raw_roi0 uncertainty.csv (UNet3D 6x = 0.6519);
* extracted_slices.npz stays below 20 MB.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[3]
REPORTS = REPO / "reports" / "v2" / "r6_20261228"
FIGS = REPORTS / "figures"
SRC = REPORTS / "source_data"
PRIMARY_TIER = "tier4_dev_per_arm_per_snr"

FIG_NAMES = (
    "fig1_problem_and_mechanism",
    "fig2_equal_line_budget",
    "fig3_calcium_fidelity_and_soma",
    "fig4_operating_envelope_and_bounds",
    "supp_fig1_q1_q2_diagnostics",
    "supp_fig2_fusion_uncertainty_timing",
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _f(x: str | None) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def test_plot_module_imports_without_torch():
    """The plot module itself must not import torch (spur_mpm.v2.__init__ is a
    separate package-level module that imports isolation.py -> torch, so load
    the script directly by file path to verify its own dependencies)."""
    path = REPO / "spur_mpm" / "v2" / "scripts" / "plot_r6_figures.py"
    src = path.read_text(encoding="utf-8")
    assert "import torch" not in src
    assert "from torch" not in src
    before = {k for k in sys.modules if "torch" in k or "cuda" in k}
    spec = importlib.util.spec_from_file_location("plot_r6_figures_cpu", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    after = {k for k in sys.modules if "torch" in k or "cuda" in k}
    assert after == before
    assert mod.DPI == 300


@pytest.mark.parametrize("name", FIG_NAMES)
def test_figure_png_and_pdf(name: str):
    png = FIGS / f"{name}.png"
    pdf = FIGS / f"{name}.pdf"
    assert png.exists() and png.stat().st_size > 20_000
    assert pdf.exists() and pdf.stat().st_size > 5_000
    with Image.open(png) as im:
        w, h = im.size
        assert w >= 3000 and h >= 2000
        assert im.format == "PNG"


def test_extracted_slices_size():
    p = SRC / "extracted_slices.npz"
    assert p.exists()
    assert p.stat().st_size < 1 * 1_000_000
    with np.load(p, allow_pickle=False) as z:
        assert "f1a_P-A_obs_vals" in z.files
        assert "f1b_obs6" in z.files
        assert "f3a_hardest_clean" in z.files
        assert "f3c_clean_mean" in z.files
        assert "f3c_roi_centroids" in z.files


def test_f1a_phase_uses_global_frame_layout():
    """Observed row phases must come from the exact global-frame allocation layout."""
    with np.load(SRC / "extracted_slices.npz", allow_pickle=False) as z:
        pa = z["f1a_P-A_phase"]
        pb = z["f1a_P-B_phase"]
        pc = z["f1a_P-C_phase"]
        assert pa.shape == (7,) and np.all(pa == 0)
        assert pb.shape == (15,) and int(pb[0]) == 1
        assert pc.shape == (30,) and np.array_equal(pc[:4], [1, 3, 0, 2])
        assert np.array_equal(pc[:8], [1, 3, 0, 2, 1, 3, 0, 2])


def test_source_data_csvs_nonempty():
    csvs = sorted(SRC.glob("fig*.csv")) + sorted(SRC.glob("supp*.csv"))
    assert len(csvs) >= 20
    for p in csvs:
        rows = _read_csv(p)
        assert rows, f"{p.name} is empty"
        assert len(rows[0]) >= 3


def test_eval_json_primary_consistency():
    """Main-text rows must be border_p1_nonneg; bridge border_p1 is separate."""
    main_files = sorted(REPORTS.glob("eval_r6_*.json"))
    idx = {}
    for p in main_files:
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("r6_q1", {}).get("dark_b0_mode") != "border_p1_nonneg":
            continue
        ky = int(d.get("ky", 4))
        for r in d["rows"]:
            assert r["dark_b0_mode"] == "border_p1_nonneg"
            assert r["r6_unified"]["primary_mode"] == "raw_roi0"
            idx[(r["photon_reduction"], r["arm"], r["sample_id"], ky)] = r["r6_unified"]["event_f1"]
    assert len(idx) >= 100
    # fig3_B exported values must match eval JSONs exactly
    f3b = _read_csv(SRC / "fig3_B_full_arm_overview.csv")
    checked = 0
    for r in f3b:
        if r["metric"] != "event_f1":
            continue
        key = (float(r["photon_factor"]), r["arm"], r["movie"], 4)
        if key in idx:
            assert abs(_f(r["value"]) - idx[key]) < 1e-9
            checked += 1
    assert checked >= 70


def test_border_p1_bridge_excluded_from_main_text():
    bridge = json.loads((REPORTS / "eval_r6_t0_bridge_p1_6x_ky4.json").read_text(encoding="utf-8"))
    bridge_rows = bridge["rows"]
    assert all(r["dark_b0_mode"] == "border_p1" for r in bridge_rows)
    bridge_f1 = {
        r["sample_id"]: r["r6_unified"]["event_f1"] for r in bridge_rows
    }
    # bridge value for 03.00 at 6x is 0.2435; nonneg value is 0.2502
    assert abs(bridge_f1["neurofinder.03.00"] - 0.2435) < 1e-3
    f3b = _read_csv(SRC / "fig3_B_full_arm_overview.csv")
    for r in f3b:
        if r["arm"] == "r5_t0_corrected" and r["metric"] == "event_f1" and r["photon_factor"] == "6":
            assert abs(_f(r["value"]) - bridge_f1[r["movie"]]) > 1e-3
    # supp1_B is the ONLY place where the bridge value appears (03.00 row)
    s1b = _read_csv(SRC / "supp1_B_domain_sensitivity.csv")
    b = [r for r in s1b if "border_p1_0300" in r and r.get("border_p1_0300")]
    assert len(b) == 1
    assert abs(_f(b[0]["border_p1_0300"]) - 0.2435) < 1e-3
    assert abs(_f(b[0]["border_p1_nonneg_0300"]) - 0.2502) < 1e-3


def test_supp1_C_gate_total_93():
    ar = _read_csv(REPORTS / "anchor_regression.csv")
    assert len(ar) == 93
    assert sum(1 for r in ar if r["passed"].lower() == "true") == 90
    assert sum(1 for r in ar if r["passed"].lower() != "true") == 3
    gates = sorted(set(r["gate"] for r in ar))
    s1c = _read_csv(SRC / "supp1_C_anchor_gates.csv")
    assert len(s1c) == 93
    assert set(r["gate"] for r in s1c) == set(gates)
    assert len(gates) == 5  # includes G1_constant_lowlight_diagnostic (3 rows)


def test_supp2_B_fp_and_amp_targets_distinct():
    s2b = _read_csv(SRC / "supp2_B_event_risk_auroc.csv")
    assert set(r["target"] for r in s2b) == {"fp", "amp_large_err"}
    fp = {r["arm"]: _f(r["auroc"]) for r in s2b
          if r["target"] == "fp" and r["photon_factor"] == "6" and r["risk_score"] == "rel_unc"}
    amp = {r["arm"]: _f(r["auroc"]) for r in s2b
           if r["target"] == "amp_large_err" and r["photon_factor"] == "6" and r["risk_score"] == "rel_unc"}
    assert fp and amp
    assert any(abs(fp[a] - amp[a]) > 0.05 for a in fp), "FP and amp_large_err bars overlap identically"
    assert max(fp.values()) < 0.75  # FP risk stays near chance
    assert max(amp.values()) > 0.60  # amplitude risk moderately informative


def test_fig2_B_matches_locked_tier4_contrasts():
    """fig2_B must match the exact 5-movie paired contrasts from tier4 primary."""
    diffs = _read_csv(REPORTS / "budget_paired_diffs.csv")
    f2b = _read_csv(SRC / "fig2_B_gain_decomposition.csv")
    assert len(f2b) == 14  # 7 contrasts x 2 factors
    expected = {
        ("1x", "Sampling: P-B − P-A"): 0.010182218407734455,
        ("6x", "Sampling: P-B − P-A"): 0.023420783114777837,
        ("1x", "Sampling: P-C − P-A"): 0.050422578730662734,
        ("6x", "Sampling: P-C − P-A"): 0.020926457143027637,
        ("1x", "Neural: T2R − T1R"): 0.052070316666302685,
        ("6x", "Neural: T2R − T1R"): 0.02992391022480439,
        ("1x", "Neural: T2R − P-C"): -0.0064735616805961845,
        ("6x", "Neural: T2R − P-C"): 0.03144341101048646,
        ("1x", "Neural: T0 − P-C"): -0.010474459900470346,
        ("6x", "Neural: T0 − P-C"): 0.037013175452301275,
        ("1x", "System: T2R − P-A"): 0.043949017050066555,
        ("6x", "System: T2R − P-A"): 0.05236986815351411,
        ("1x", "System: T2R − P-B"): 0.0337667986423321,
        ("6x", "System: T2R − P-B"): 0.028949085038736267,
    }
    for (fac, label), val in expected.items():
        row = next(r for r in f2b if r["photon_factor"] == fac and r["contrast"] == label)
        assert row["tier"] == PRIMARY_TIER
        assert int(row["n_movies"]) == 5
        assert abs(_f(row["mean_delta"]) - val) < 1e-12
        if label.startswith("Sampling: "):
            hi, lo = label.split(": ")[1].split(" − ")
            sub = [r for r in diffs if r["photon_factor"] == fac and r["tier"] == PRIMARY_TIER
                   and r["is_primary"].lower() == "true" and r["interpolator"] == "linear"
                   and r["metric"] == "event_f1" and r["alloc_hi"] == hi and r["alloc_lo"] == lo]
            assert len(sub) == 5
            assert abs(np.mean([_f(r["delta"]) for r in sub]) - val) < 1e-12
    # Explicit negative results must stay visible.
    assert _f(next(r for r in f2b if r["photon_factor"] == "1x"
                   and r["contrast"] == "Neural: T2R − P-C")["mean_delta"]) < 0
    assert _f(next(r for r in f2b if r["photon_factor"] == "1x"
                   and r["contrast"] == "Neural: T0 − P-C")["mean_delta"]) < 0


def test_paired_diffs_and_structure_consistency():
    # TYX-S structure metrics (not historical ZYX)
    st = _read_csv(REPORTS / "structure.csv")
    f3d = _read_csv(SRC / "fig3_D_tyx_s_structure.csv")
    mean_ret = [r for r in st if r["photon_factor"] == "6" and r["method"] == "r6_t2r_full"]
    expected_ret = np.mean([_f(r["soma_annulus_cnr_mean_proj_retention"]) for r in mean_ret])
    assert abs(expected_ret - _f(next(
        r["mean"] for r in f3d if r["metric"] == "soma_annulus_cnr_mean_proj_retention"
        and r["method"] == "r6_t2r_full"))) < 1e-9


def test_fusion_and_uncertainty_consistency():
    fu = _read_csv(REPORTS / "fusion.csv")
    f1c = _read_csv(SRC / "fig1_C_fusion_tradeoff.csv")
    hard = [r for r in fu if r["photon_factor"] == "6" and r["fusion_mode"] == "hard"]
    hard_fp = np.mean([_f(r["fp_per_min_per_cell"]) for r in hard])
    assert 5.0 < hard_fp < 6.0
    hard_src = _f(next(r["fp_per_min_per_cell"] for r in f1c if r["fusion_mode"] == "hard"))
    assert hard_src > 4.0
    unc = _read_csv(REPORTS / "uncertainty.csv")
    f4d = _read_csv(SRC / "fig4_D_intensity_calibration.csv")
    t2 = [r for r in unc if r["section"] == "intensity_calibration" and r["scope"] == "mean_5movies"
          and r["arm"] == "r6_t2r_full" and r["photon_factor"] == "1"][0]
    assert abs(_f(t2["roi_picp90"]) - 0.915892) < 1e-4
    assert any(r["arm"] == "r6_t2r_full" and r["photon_factor"] == "1"
               and abs(_f(r["roi_picp90"]) - _f(t2["roi_picp90"])) < 1e-9 for r in f4d)


def test_fig2_B_sampling_contrasts_zero_deviation_vs_paired_diffs():
    """Every sampling contrast in fig2_B equals the exact 5-movie mean of
    tier4_dev_per_arm_per_snr is_primary rows of budget_paired_diffs.csv."""
    diffs = _read_csv(REPORTS / "budget_paired_diffs.csv")
    f2b = _read_csv(SRC / "fig2_B_gain_decomposition.csv")
    for fac in ("1x", "6x"):
        for hi, lo in (("P-B", "P-A"), ("P-C", "P-A")):
            sub = [r for r in diffs if r["photon_factor"] == fac
                   and r["tier"] == PRIMARY_TIER and r["is_primary"].lower() == "true"
                   and r["interpolator"] == "linear"
                   and r["metric"] == "event_f1" and r["alloc_hi"] == hi and r["alloc_lo"] == lo]
            assert len(sub) == 5
            expected = sum(_f(r["delta"]) for r in sub) / len(sub)
            row = next(r for r in f2b if r["photon_factor"] == fac
                       and r["contrast"] == f"Sampling: {hi} − {lo}")
            assert abs(_f(row["mean_delta"]) - expected) < 1e-12


def test_fig1_A_raster_exact_25_percent():
    """Each 8x8 scan raster lights exactly 16/64 = 25% of the cells."""
    f1a = _read_csv(SRC / "fig1_A_equal_line_raster.csv")
    assert {r["scheme"] for r in f1a} == {"P-A", "P-B", "P-C"}
    for r in f1a:
        assert int(r["raster_lit_cells"]) == 16
        assert int(r["raster_cells"]) == 64
        assert int(r["start_phase"]) == 0
        assert r["window"] == "[1090,1120)"
        vals = [float(v) for v in r["observed_roi_adu"].split(";")]
        frames = [int(v) for v in r["frames"].split(";")]
        assert len(vals) == len(frames) and len(frames) >= 7
        assert 1104 in frames  # true peak covered by every real mask
    # Three arms must NOT share identical first sample or stop before the peak.
    firsts = [float(r["observed_roi_adu"].split(";")[0]) for r in f1a]
    assert len(set(round(v, 2) for v in firsts)) == 3


def test_fig1_B_three_real_pass1_old_formula_values():
    """Fig 1B left bars are 3 distinct real pass1 old-formula diagnostics."""
    f1b = _read_csv(SRC / "fig1_B_q2_baseline.csv")
    bars = [r for r in f1b if r.get("old_fixed_bias_pct")]
    assert len(bars) == 3
    ar = _read_csv(REPORTS / "anchor_regression.csv")
    bias = {r["case"]: float(r["value"]) for r in ar if r["stat"] == "mean_bias_pct"}
    for r, expected_old in zip(bars, (-90.13293566323001, -31.46759036675903, -45.69116830825806)):
        assert r["old_formula_case"].startswith("OLD_draft_no_deadzone_")
        assert r["old_formula_case"].endswith("_pass1")
        assert abs(_f(r["old_fixed_bias_pct"]) - expected_old) < 1e-9
        assert abs(bias[r["old_formula_case"]] - expected_old) < 1e-9
        assert abs(bias[r["v2_r6_case"]] - _f(r["v2_temporal_loo_bias_pct"])) < 1e-9
        assert abs(_f(r["v2_temporal_loo_bias_pct"])) < 5.0
    # Right decomposition uses real 6x Y_obs, not clean 1x as observation.
    dec = [r for r in f1b if r.get("decomposition")]
    assert len(dec) == 1 and dec[0]["loo_version"] == "v2_r6_temporal_loo"
    assert abs(_f(dec[0]["y_obs_6x_kadu_mean"]) - _f(dec[0]["clean_1x_ref_kadu_mean"])) > 0.01


def test_fig2_A_pointwise_waveforms_both_examples():
    """Short and burst examples each export 30/75 unique frames in seconds."""
    rows = _read_csv(SRC / "fig2_A_waveforms.csv")
    for ex, n in (("short", 30), ("burst", 75)):
        sub = [r for r in rows if r["example"] == ex]
        assert len(sub) == n
        assert len({int(r["frame"]) for r in sub}) == n
        assert all(np.isfinite(_f(r["clean_dff"])) for r in sub)
        for pname in ("P-A", "P-B", "P-C"):
            assert sum(1 for r in sub if r[f"{pname}_obs_dff"] != "") >= 7
            assert any(np.isfinite(_f(r[f"{pname}_analytic_dff"])) for r in sub)


def test_fig2_C_full_19point_neural_froc_tier4():
    """All 7 arms x 2 photon factors export a complete 19-point z grid on tier4."""
    f2c = _read_csv(SRC / "fig2_C_froc.csv")
    arms = ("P-A", "P-B", "P-C", "T0", "T1R", "T2R", "UNet3D")
    for fac in ("1x", "6x"):
        for arm in arms:
            sub = [r for r in f2c if r["photon_factor"] == fac and r["arm"] == arm]
            assert len(sub) == 19, (fac, arm, len(sub))
            assert {r["tier"] for r in sub} == {
                PRIMARY_TIER if arm in ("P-A", "P-B", "P-C") else "stage2_neural"}
            assert len({float(r["z"]) for r in sub}) == 19
            assert any(abs(float(r["z"]) - 3.0) < 1e-9 for r in sub)


def test_fig2_D_t2r_n_movies_5_obs_same_frame():
    """Fig 2D T2R uses ONLY r6_t2r_full (5 movies) in obs_same_frame."""
    sd = _read_csv(SRC / "fig2_D_strata_recall.csv")
    t2r = [r for r in sd if r["arm"] == "T2R"]
    assert t2r and all(r["source_arm"] == "r6_t2r_full" for r in t2r)
    assert all(int(r["n_movies"]) == 5 for r in t2r if r["stratum"] != "obs_no_observed_frame")
    assert not any(r["stratum"] == "obs_no_observed_frame" and r["mean_recall"] for r in t2r)
    same = next(r for r in t2r if r["stratum"] == "obs_same_frame")
    assert abs(_f(same["mean_recall"]) - 0.3440) < 1e-3
    short = next(r for r in t2r if r["stratum"] == "duration_short")
    assert abs(_f(short["mean_recall"]) - 0.2968) < 1e-3
    # P-C analytic uses tier4 primary and shares obs_same_frame with T2R.
    pc = [r for r in sd if r["arm"] == "P-C"]
    assert all(r["source_arm"] == "P-C_analytic" for r in pc)
    assert any(r["stratum"] == "obs_same_frame" for r in pc)


def test_fig3_A_true_raw_roi0_no_bias():
    """Fig 3A reads mu-based raw_roi0, removing the old +495.6 ADU bias."""
    rows = _read_csv(SRC / "fig3_A_physical_waveforms.csv")
    hardest_i0 = next(r for r in rows if r["movie"] == "neurofinder.03.00" and r["arm"] == "I0_psis_st")
    assert 2600.0 < _f(hardest_i0["mean_adu"]) < 2720.0  # ~2662 ADU, not 3157.9
    assert len([r for r in rows if r["movie"] == "neurofinder.03.00"]) == 6


def test_fig3_C_red_line_intersects_both_real_rois():
    """The bilinear profile line must intersect real 04.00 ROI 136 and 137 masks."""
    spec = importlib.util.spec_from_file_location(
        "plot_r6_figures_cpu_c", REPO / "spur_mpm" / "v2" / "scripts" / "plot_r6_figures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    records = mod._load_records()
    raw = np.load(mod.DEFAULT_NF_NPY / "neurofinder.04.00.npy", mmap_mode="r")
    masks = mod._roi_masks("neurofinder.04.00", raw.shape[1:], records)
    y1, x1, y2, x2 = (np.load(SRC / "extracted_slices.npz")["f3c_line"]).tolist()
    yy = np.linspace(y1, y2, 256)
    xx = np.linspace(x1, x2, 256)
    gy = np.clip(np.rint(yy).astype(int), 0, raw.shape[1] - 1)
    gx = np.clip(np.rint(xx).astype(int), 0, raw.shape[2] - 1)
    for roi in (136, 137):
        assert bool(masks[roi][gy, gx].any()), f"red line misses real ROI {roi}"
        ys, xs = np.nonzero(masks[roi])
        cy, cx = float(ys.mean()), float(xs.mean())
        assert abs(cy - (259.31 if roi == 136 else 264.00)) < 0.1
        assert abs(cx - (446.09 if roi == 136 else 455.17)) < 0.1
    prof = _read_csv(SRC / "fig3_C_tyx_soma_profile.csv")
    assert len(prof) == 128 * 5  # 5 arms x 128 bilinear samples


def test_fig4_D_true_raw_roi0_calibration():
    """Fig 4D matches true raw_roi0 uncertainty.csv including UNet3D 6x = 0.6519."""
    unc = _read_csv(REPORTS / "uncertainty.csv")
    cal = {(r["arm"], r["photon_factor"]): _f(r["roi_picp90"])
           for r in unc if r["section"] == "intensity_calibration" and r["scope"] == "mean_5movies"}
    f4d = _read_csv(SRC / "fig4_D_intensity_calibration.csv")
    for r in f4d:
        assert abs(_f(r["roi_picp90"]) - cal[(r["arm"], r["photon_factor"])]) < 1e-12
    assert abs(cal[("unet3d_l1_psis_ky4", "6")] - 0.651855) < 1e-4
    assert abs(cal[("r6_t2r_full", "1")] - 0.915892) < 1e-4
    assert abs(cal[("r5_t0_corrected", "1")] - 0.896347) < 1e-4


def test_supp2_C_timing_rows_match_timing_json():
    """supp2_C_timing.csv must be populated from timing.json (>=7 rows, r6_t2r_full)."""
    timing = json.loads((REPORTS / "timing.json").read_text(encoding="utf-8"))
    s2c = _read_csv(SRC / "supp2_C_timing.csv")
    assert len(s2c) >= 7
    assert len(s2c) == len(timing["arms"])
    assert any(r["arm"] == "r6_t2r_full@1x" for r in s2c)
    assert any(r["arm"] == "r5_t0_corrected@1x" for r in s2c)
    for r in s2c:
        a = timing["arms"][r["arm"]]
        assert abs(_f(r["total_cold_s_median"]) - a["total_cold_s"]["median"]) < 1e-9
        assert abs(_f(r["total_hot_s_median"]) - a["total_hot_s"]["median"]) < 1e-9
        assert abs(_f(r["throughput_fps_median"]) - a["throughput_fps_median"]) < 1e-9
        assert abs(_f(r["peak_allocated_gib"]) - a["peak_allocated_mb"] / 1024.0) < 1e-9
        assert abs(_f(r["peak_reserved_gib"]) - a["peak_reserved_mb"] / 1024.0) < 1e-9
    # Honest real-time verdict: neural T2R cold/hot throughput below 6.75-8.0 Hz.
    t2r = next(r for r in s2c if r["arm"] == "r6_t2r_full@1x")
    assert 2.0 < _f(t2r["throughput_fps_median"]) < 3.0
    assert _f(t2r["total_cold_s_median"]) > 512.0 / 8.0


def test_fig4_A_neural_operating_points_complete():
    rows = _read_csv(SRC / "fig4_A_operating_envelope.csv")
    for arm in ("r5_t0_corrected", "r6_t1r_control", "r6_t2r_full"):
        sub = [r for r in rows if r["arm"] == arm]
        assert len(sub) == 6
        assert {(int(r["ky"]), float(r["photon_factor"])) for r in sub} == {
            (2, 1.0), (4, 1.0), (8, 1.0), (2, 6.0), (4, 6.0), (8, 6.0)}
        assert all(np.isfinite(_f(r["event_f1"])) for r in sub)


def test_fig4_C_0300_uses_ky4_t2r():
    src = _read_csv(SRC / "fig4_C_shift_null.csv")
    row = next(r for r in src if r["movie"] == "03.00")
    metrics = _read_csv(REPORTS / "metrics_per_movie.csv")
    m = next(r for r in metrics if r["movie"] == "neurofinder.03.00"
             and r["arm"] == "r6_t2r_full" and r["photon_factor"] == "6"
             and r["ky"] == "4" and r["geometry"] == "psis"
             and r["dark_b0_mode"] == "border_p1_nonneg")
    assert abs(_f(row["observed_f1"]) - _f(m["event_f1"])) < 1e-6


def test_fig3_B_ky4_means_match_metrics():
    src = _read_csv(SRC / "fig3_B_full_arm_overview.csv")
    metrics = _read_csv(REPORTS / "metrics_per_movie.csv")
    for arm in ("I0_linear_psis", "I0_psis_st", "I0_gauss_psis",
                "unet3d_l1_psis_ky4", "r5_t0_corrected",
                "r6_t1r_control", "r6_t2r_full"):
        for fac, mfac in (("1.0", "1"), ("6.0", "6")):
            vals = [_f(r["event_f1"]) for r in metrics
                    if r["arm"] == arm and r["photon_factor"] == mfac
                    and r["ky"] == "4" and r["geometry"] == "psis"
                    and r["dark_b0_mode"] == "border_p1_nonneg"
                    and r["movie"] in {"neurofinder.02.01", "neurofinder.01.00",
                                       "neurofinder.01.01", "neurofinder.03.00", "neurofinder.04.00"}]
            out = [_f(r["value"]) for r in src if r["arm"] == arm and r["metric"] == "event_f1"
                   and r["photon_factor"] == fac]
            assert len(vals) == 5 and len(out) == 5
            assert abs(np.mean(vals) - np.mean(out)) < 1e-6


def test_no_master_table_dependency():
    src = (REPO / "spur_mpm" / "v2" / "scripts" / "plot_r6_figures.py").read_text(encoding="utf-8")
    # Check actual code lines only (strings mentioning forbidden names in the
    # docstring's honesty contract are documentation, not reads).
    body = src.split('"""', 2)[-1]
    for forbidden in ("metrics_per_movie.csv", "summary.md"):
        assert forbidden not in body
    assert '"froc.csv"' not in body and "'froc.csv'" not in body
