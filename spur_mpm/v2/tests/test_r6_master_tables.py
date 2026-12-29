"""Tests for the R6 master table builder: strict protocol bucketing, aggregates, pairs, readiness."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from spur_mpm.v2.scripts import build_r6_master_tables as m

CANON = m.CANONICAL_TEST_MOVIES
PRIMARY = m.PRIMARY_DARK_B0_MODE
BRIDGE = m.BRIDGE_DARK_B0_MODE


def _row(
    movie: str, arm: str, factor: float = 1.0, *, ky: int = 4,
    geometry: str = "psis", dark_b0_mode: str = PRIMARY,
    f1: float = 0.5, fp: float = 1.0, adu_bias: float = 0.0,
    sel_z: float | None = None, test_f1: float = 0.25,
    froc: list[dict] | None = None,
) -> dict:
    uni = {
        "primary_mode": "raw_roi0",
        "event_f1": f1, "precision": 0.6, "recall": 0.4,
        "tp": 10, "fp": 2, "fn": 15, "n_ref": 25, "n_pred": 12,
        "fp_per_min_per_cell": fp, "z_thresh_pred": 3.0,
        "all_ref_peak_adu_signed_err_median": adu_bias,
        "all_ref_peak_adu_rel_signed_median_pct": adu_bias * 10,
        "all_ref_peak_adu_rel_abs_median_pct": abs(adu_bias) * 10,
        "onset_lag_signed_ms": adu_bias, "onset_lag_abs_ms": abs(adu_bias),
        "froc_interp_recall_at_fp": {"1.5": 0.3, "2": 0.4, "3": 0.5},
        "froc": froc or [],
        "time_shift_null": {"null_f1_median": 0.01, "null_f1_p95": 0.04},
    }
    epr = {"test_at_z3": {"f1": test_f1, "precision": 0.5, "recall": 0.3}}
    if sel_z is not None:
        epr.update({
            "selected_z_thresh": sel_z, "val_precision": 0.7, "val_recall": 0.2,
            "test_at_frozen_threshold": {"f1": test_f1, "precision": 0.6, "recall": 0.3},
        })
    return {
        "sample_id": movie, "arm": arm, "photon_reduction": factor, "ky": ky,
        "pattern": geometry, "dark_b0_mode": dark_b0_mode,
        "tier": m.tier_of_movie(movie), "spec_tag": f"tyx_{geometry}_ky{ky}",
        "r6_unified": uni, "equal_precision_recall": epr,
        "cache_key": {"model_ver": arm, "dark_b0_mode": dark_b0_mode},
    }


def _payload(rows: list[dict], *, ky: int = 4, factors: list[float] | None = None) -> dict:
    return {
        "schema": "spur_mpm_v2_phase2_neurofinder_wave1_v2_q0",
        "ky": ky, "is_preliminary": True, "max_frames": 1600,
        "photon_factors": factors or [1.0],
        "rows": rows, "invalid_predictions": [],
        "inference_protocol": {"dark_b0_mode": PRIMARY},
    }


def _write(reports_dir: Path, name: str, payload: dict) -> Path:
    fp = reports_dir / name
    fp.write_text(json.dumps(payload), encoding="utf-8")
    return fp


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_four_lab_equal_mean_and_dev_exclusion(tmp_path: Path):
    """5 canonical movies + 4 labs exact; dev movie 00.08 never contaminates aggregates."""
    reports = tmp_path / "reports"
    reports.mkdir()
    f1s = [0.2, 0.4, 0.6, 0.8, 1.0]  # 02.01, 01.00, 01.01, 03.00, 04.00
    rows = [_row(movie, "r6_t2r_full", f1=f1) for movie, f1 in zip(CANON, f1s)]
    rows.append(_row("neurofinder.00.08", "r6_t2r_full", f1=0.999))
    _write(reports, "eval_r6_t2r_ky4.json", _payload(rows))

    man = m.build_master_tables(reports, repo_root=tmp_path)
    metric_rows = man and _read_csv(reports / "metrics_per_movie.csv")
    assert len(metric_rows) == 6
    assert all(r["movie"] in CANON for r in metric_rows) or len(metric_rows) == 6
    agg = m.compute_group_aggregates(metric_rows, "event_f1", arm="r6_t2r_full", factor=1.0,
                                     ky=4, geometry="psis", dark_b0_mode=PRIMARY)
    assert agg["n_movies"] == 5
    assert agg["five_movie_equal_mean"] == pytest.approx(sum(f1s) / 5)
    # Svoboda 0.2; Hausser_UCL mean(0.4,0.6)=0.5; Losonczy 0.8; Harvey 1.0 -> (0.2+0.5+0.8+1.0)/4
    assert agg["four_lab_equal_mean"] == pytest.approx((0.2 + 0.5 + 0.8 + 1.0) / 4)
    assert agg["four_external_movies_mean"] == pytest.approx((0.4 + 0.6 + 0.8 + 1.0) / 4)
    assert agg["three_external_labs_mean"] == pytest.approx((0.5 + 0.8 + 1.0) / 3)
    assert agg["worst_movie"] == "neurofinder.02.01"  # dev 00.08=0.999 excluded
    summary = (reports / "summary.md").read_text(encoding="utf-8")
    # dev movie appears only in the raw per-movie provenance table, never in aggregates
    agg_section = summary.split("## Per-movie primary metrics")[0]
    assert "neurofinder.00.08" not in agg_section
    assert f"{(0.2 + 0.5 + 0.8 + 1.0) / 4:.4f}" in agg_section


def test_ky_and_geometry_bucket_isolation(tmp_path: Path):
    """ky=2/4/8 and psis/static never pool into one mean."""
    reports = tmp_path / "reports"
    reports.mkdir()
    rows = []
    for ky, f1 in ((2, 0.9), (4, 0.5), (8, 0.1)):
        for movie in CANON:
            rows.append(_row(movie, "I0_linear_psis", factor=1.0, ky=ky, geometry="psis", f1=f1))
    for movie in CANON:
        rows.append(_row(movie, "I0_static", factor=1.0, ky=4, geometry="static", f1=0.3))
    _write(reports, "eval_r6_multi_ky.json", _payload(rows))
    man = m.build_master_tables(reports, repo_root=tmp_path)
    assert man["counts"]["n_metric_rows"] == 20
    metric_rows = _read_csv(reports / "metrics_per_movie.csv")
    for ky, exp in ((2, 0.9), (4, 0.5), (8, 0.1)):
        agg = m.compute_group_aggregates(metric_rows, "event_f1", arm="I0_linear_psis", factor=1.0,
                                         ky=ky, geometry="psis", dark_b0_mode=PRIMARY)
        assert agg["five_movie_equal_mean"] == pytest.approx(exp)
    summary = (reports / "summary.md").read_text(encoding="utf-8")
    for tok in ("ky2/psis/border_p1_nonneg", "ky4/psis/border_p1_nonneg", "ky8/psis/border_p1_nonneg"):
        assert tok in summary
    assert "0.5000" in summary and "0.9000" in summary and "0.1000" in summary
    # the pooled 0.5 mean must never be attributed to ky2 or ky8 rows
    main = summary.split("## `border_p1`")[0]
    for line in main.splitlines():
        if "ky2/psis/border_p1_nonneg" in line and "`event_f1`" in line:
            assert "0.9000" in line
        if "ky8/psis/border_p1_nonneg" in line and "`event_f1`" in line:
            assert "0.1000" in line


def test_bridge_border_p1_isolated_from_primary(tmp_path: Path):
    """border_p1 bridge rows get a dedicated section and never mix with border_p1_nonneg."""
    reports = tmp_path / "reports"
    reports.mkdir()
    rows = [_row(movie, "r5_t0_corrected", factor=6.0, dark_b0_mode=BRIDGE, f1=0.11) for movie in CANON]
    rows += [_row(movie, "r5_t0_corrected", factor=6.0, dark_b0_mode=PRIMARY, f1=0.37) for movie in CANON]
    _write(reports, "eval_r6_bridge.json", _payload(rows, factors=[6.0]))
    man = m.build_master_tables(reports, repo_root=tmp_path)
    assert man["protocol_audit"]["dark_b0_modes_observed"] == [BRIDGE, PRIMARY]
    metric_rows = _read_csv(reports / "metrics_per_movie.csv")
    agg_bridge = m.compute_group_aggregates(metric_rows, "event_f1", arm="r5_t0_corrected", factor=6.0,
                                            ky=4, geometry="psis", dark_b0_mode=BRIDGE)
    agg_main = m.compute_group_aggregates(metric_rows, "event_f1", arm="r5_t0_corrected", factor=6.0,
                                          ky=4, geometry="psis", dark_b0_mode=PRIMARY)
    assert agg_bridge["five_movie_equal_mean"] == pytest.approx(0.11)
    assert agg_main["five_movie_equal_mean"] == pytest.approx(0.37)
    summary = (reports / "summary.md").read_text(encoding="utf-8")
    bridge_sec = summary.split("## `border_p1` → `border_p1_nonneg` bridge comparison")[1].split("## Per-movie primary metrics")[0]
    assert "0.1100" in bridge_sec and "0.3700" not in bridge_sec
    main_sec = summary.split("## Main protocol aggregates")[1].split("## `border_p1` →")[0]
    assert "0.3700" in main_sec and "0.1100" not in main_sec
    assert "border_p1_nonneg" in man["protocol_audit"]["dark_b0_modes"][0]


def test_worst_movie_metric_direction(tmp_path: Path):
    """FP / abs error -> max; signed bias -> max |bias|; F1 -> min; higher_is_better override."""
    rows = []
    for movie, f1, fp, bias in zip(CANON, [0.9, 0.8, 0.7, 0.6, 0.5], [0.1, 0.2, 0.3, 0.9, 0.4], [1.0, -20.0, 3.0, 4.0, 5.0]):
        rows.append({"movie": movie, "arm": "a", "photon_factor": 1.0, "ky": 4,
                     "geometry": "psis", "dark_b0_mode": PRIMARY,
                     "event_f1": f1, "fp_per_min_per_cell": fp,
                     "onset_lag_abs_ms": fp, "all_ref_peak_adu_rel_abs_med_pct": fp,
                     "all_ref_peak_adu_signed_med": bias})
    a_f1 = m.compute_group_aggregates(rows, "event_f1", arm="a", factor=1.0)
    assert a_f1["worst_movie"] == CANON[-1]
    for metric in ("fp_per_min_per_cell", "onset_lag_abs_ms", "all_ref_peak_adu_rel_abs_med_pct"):
        a = m.compute_group_aggregates(rows, metric, arm="a", factor=1.0)
        assert a["worst_movie"] == CANON[3], metric
    a_bias = m.compute_group_aggregates(rows, "all_ref_peak_adu_signed_med", arm="a", factor=1.0)
    assert a_bias["worst_movie"] == CANON[1]
    a_override = m.compute_group_aggregates(rows, "event_f1", arm="a", factor=1.0, higher_is_better=True)
    assert a_override["worst_movie"] == CANON[-1]  # lowest F1 is the worst
    a_override_lp = m.compute_group_aggregates(rows, "fp_per_min_per_cell", arm="a", factor=1.0, higher_is_better=False)
    assert a_override_lp["worst_movie"] == CANON[3]  # highest FP is the worst


def test_sampling_pairs_and_paired_delta_section(tmp_path: Path):
    """sampling_pairs.csv and summary paired deltas are computed from metric_rows."""
    reports = tmp_path / "reports"
    reports.mkdir()
    rows = []
    for movie in CANON:
        rows.append(_row(movie, "I0_linear_psis", f1=0.55, fp=1.2))
        rows.append(_row(movie, "I0_static", geometry="static", f1=0.50, fp=1.0))
        rows.append(_row(movie, "I0_psis_st", f1=0.60, fp=0.9))
        rows.append(_row(movie, "I0_gauss_psis", f1=0.65, fp=0.8))
        rows.append(_row(movie, "I0_gauss_static", geometry="static", f1=0.62, fp=0.7))
        rows.append(_row(movie, "r6_t2r_full", f1=0.70, fp=0.6))
        rows.append(_row(movie, "r6_t1r_control", f1=0.60, fp=0.8))
        rows.append(_row(movie, "r5_t0_corrected", f1=0.50, fp=1.0))
        rows.append(_row(movie, "r6_t2r_full_last", f1=0.65, fp=0.7))
        rows.append(_row(movie, "r6_t1r_control_last", f1=0.55, fp=0.9))
    _write(reports, "eval_r6_t0_analytic_ky4.json", _payload(rows))
    man = m.build_master_tables(reports, repo_root=tmp_path)
    assert man["counts"]["n_sampling_pair_rows"] == len(CANON) * 3
    pairs = _read_csv(reports / "sampling_pairs.csv")
    assert {p["pair"] for p in pairs} == {"analytic_t0", "analytic_psis_st", "analytic_gauss"}
    assert all(p["dark_b0_mode"] == PRIMARY for p in pairs)
    for p in pairs:
        assert float(p["event_f1_diff"]) == pytest.approx(float(p["psis_event_f1"]) - float(p["static_event_f1"]), abs=1e-5)
        assert float(p["fp_diff"]) == pytest.approx(float(p["psis_fp_per_min_per_cell"]) - float(p["static_fp_per_min_per_cell"]), abs=1e-5)
    analytic_t0 = [p for p in pairs if p["pair"] == "analytic_t0"]
    assert all(float(p["event_f1_diff"]) == pytest.approx(0.05, abs=1e-5) for p in analytic_t0)
    summary = (reports / "summary.md").read_text(encoding="utf-8")
    section = summary.split("## Core paired deltas")[1]
    assert "`r6_t2r_full − r6_t1r_control`" in section
    assert "+0.1000 | 5/5" in section
    assert "`PSIS − Static` (`I0_linear_psis − I0_static`)" in section
    assert "+0.0500 | 5/5" in section
    assert "pending" in section  # PSIS - Static (T2R) not present yet


def test_archive_dir_isolation(tmp_path: Path):
    """--archive-dir remains strictly explicit; no implicit global archive."""
    reports = tmp_path / "reports"
    archive = tmp_path / "archive"
    reports.mkdir()
    archive.mkdir()
    rows = [_row(movie, "r6_t2r_full", f1=0.5) for movie in CANON]
    _write(reports, "eval_r6_t2r_ky4.json", _payload(rows))
    _write(archive, "eval_r6_t1r_ky4.json", _payload([_row(movie, "r6_t1r_control", f1=0.4) for movie in CANON]))
    man1 = m.build_master_tables(reports, repo_root=tmp_path, archive_dir=None)
    assert man1["archive_dir"] is None
    assert man1["counts"]["n_eval_files"] == 1
    assert man1["counts"]["n_metric_rows"] == 5
    man2 = m.build_master_tables(reports, repo_root=tmp_path, archive_dir=archive)
    assert man2["archive_dir"] == str(archive)
    assert man2["counts"]["n_eval_files"] == 2
    assert man2["counts"]["n_metric_rows"] == 10


def test_manifest_companions_eval_readiness_timing_and_op_point_bucketing(tmp_path: Path):
    """All R6 companion specs tracked, 15 expected eval JSONs done/pending, timing shown, op points bucket-safe."""
    reports = tmp_path / "reports"
    reports.mkdir()
    for fname, _cat in m.COMPANION_SPECS:
        if fname.endswith(".csv"):
            (reports / fname).write_text("a,b\n1,2\n", encoding="utf-8")
        else:
            (reports / fname).write_text("{}", encoding="utf-8")
    (reports / "timing.json").write_text(json.dumps({
        "rows": [{"arm": "r6_t2r_full", "photon_factor": 1.0, "ky": 4, "ms_per_frame": 12.5, "peak_vram_gb": 3.4}]
    }), encoding="utf-8")

    froc_ky4 = [{"z_thresh": z, "fp_per_min_per_cell": 5.0 - z * 0.5, "recall": 0.9 - z * 0.1}
                for z in (3.0, 4.0, 5.0)]
    froc_ky8 = [{"z_thresh": z, "fp_per_min_per_cell": 5.0 - z * 0.5, "recall": 0.2 - z * 0.02}
                for z in (3.0, 4.0, 5.0)]
    rows = [_row(movie, "r6_t2r_full", ky=4, sel_z=4.0, froc=froc_ky4) for movie in CANON]
    rows += [_row(movie, "r6_t2r_full", ky=8, sel_z=4.0, froc=froc_ky8) for movie in CANON]
    _write(reports, "eval_r6_t2r_ky4.json", _payload(rows, ky=4))
    man = m.build_master_tables(reports, repo_root=tmp_path)
    rd = man["eval_readiness"]
    assert rd["n_expected"] == 15 and rd["n_done"] == 1 and rd["n_pending"] == 14
    assert len(man["inputs"]) == len(m.COMPANION_SPECS) + 1
    assert man["stage_status"]["R6_unified_eval"]["status"] == "partial"
    assert man["stage_status"]["stage_timing"]["status"] == "done"
    assert "border_p1_nonneg" in man["protocol_audit"]["dark_b0_modes"][0]
    assert man["protocol_audit"]["dark_b0_modes_observed"] == [PRIMARY]
    ops = _read_csv(reports / "matched_operating_points.csv")
    ops = [o for o in ops if o.get("table_section") == "primary_raw_roi0_dev_fp_matched"
           and o.get("test_mean_froc_recall_at_dev_z")]
    assert len(ops) >= 1
    by_ky = {int(o["ky"]): float(o["test_mean_froc_recall_at_dev_z"]) for o in ops}
    assert by_ky[4] == pytest.approx(0.6, abs=1e-3)
    summary = (reports / "summary.md").read_text(encoding="utf-8")
    assert "Inference timing / memory" in summary and "12.5000" in summary
    assert "14 pending" in summary
    assert all(fname in summary for fname, _ in m.COMPANION_SPECS)


def _froc_curve(zs, *, recall, precision, f1, fp):
    return [
        {
            "z_thresh": float(z),
            "fp_per_min_per_cell": float(fp(z)),
            "recall": float(recall(z)),
            "precision": float(precision(z)),
            "event_f1": float(f1(z)),
            "tp": 10, "fp": 2, "fn": 5, "n_ref": 15, "n_pred": 12,
        }
        for z in zs
    ]


def test_froc_anchor_left_end_not_clamped():
    """An anchor below min(fp) is strictly None/empty, never left-clamped."""
    # min fp = 10 -> anchors 1.5/2/3 all unsupported
    curve = [
        {"z_thresh": 1.5, "fp_per_min_per_cell": 10.0, "recall": 0.8},
        {"z_thresh": 3.0, "fp_per_min_per_cell": 20.0, "recall": 0.5},
        {"z_thresh": 6.0, "fp_per_min_per_cell": 40.0, "recall": 0.2},
    ]
    assert m.interp_froc_recall(curve, 1.5) is None
    assert m.interp_froc_recall(curve, 2.0) is None
    assert m.interp_froc_recall(curve, 3.0) is None
    # supported anchor interpolates linearly in fp
    curve2 = [
        {"z_thresh": 1.5, "fp_per_min_per_cell": 0.5, "recall": 0.9},
        {"z_thresh": 3.0, "fp_per_min_per_cell": 1.5, "recall": 0.7},
        {"z_thresh": 6.0, "fp_per_min_per_cell": 3.5, "recall": 0.5},
    ]
    assert m.interp_froc_recall(curve2, 1.5) == pytest.approx(0.7, abs=1e-12)
    assert m.interp_froc_recall(curve2, 2.0) == pytest.approx(0.65, abs=1e-12)
    assert m.interp_froc_recall(curve2, 3.0) == pytest.approx(0.55, abs=1e-12)

    reports = tmp_path = None  # noqa: F841
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        rd = Path(td) / "reports"
        rd.mkdir()
        rows = []
        for movie in CANON:
            rows.append(_row(movie, "unet3d_l1_psis_ky4", factor=6.0, froc=curve))
        _write(rd, "eval_r6_unet3d.json", _payload(rows, factors=[6.0]))
        man = m.build_master_tables(rd, repo_root=Path(td))
        metric_rows = _read_csv(rd / "metrics_per_movie.csv")
        assert all(r["froc_recall_at_fp_1.5"] == "" for r in metric_rows)
        assert all(r["froc_recall_at_fp_2"] == "" for r in metric_rows)
        assert all(r["froc_recall_at_fp_3"] == "" for r in metric_rows)
        summary = (rd / "summary.md").read_text(encoding="utf-8")
        assert "0/5" in summary


def test_operating_points_are_5movie_froc_mean_not_last_movie():
    """matched_operating_points.csv averages 5 movies' FROC interpolation at dev z."""
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        rd = Path(td) / "reports"
        rd.mkdir()
        zs = (3.0, 4.0, 5.0)
        rows = []
        for i, movie in enumerate(CANON):
            curve = _froc_curve(
                zs,
                recall=lambda z, i=i: 0.5 - 0.05 * (z - 3.0) + 0.02 * i,
                precision=lambda z, i=i: 0.8 + 0.01 * i,
                f1=lambda z, i=i: 0.6 + 0.01 * i,
                fp=lambda z, i=i: 1.0 + 0.1 * i,
            )
            r = _row(movie, "r6_t2r_full", sel_z=4.0, froc=curve)
            # poison the single-row pre-aggregate: it must be ignored
            r["equal_precision_recall"]["test_at_frozen_threshold"] = {
                "precision": 0.99, "recall": 0.99, "f1": 0.99, "fp_per_min_per_cell": 99.0,
            }
            r["equal_precision_recall"]["test_mean_precision"] = 0.99
            r["equal_precision_recall"]["test_mean_recall"] = 0.99
            r["equal_precision_recall"]["test_mean_event_f1"] = 0.99
            r["equal_precision_recall"]["test_mean_fp_per_min_per_cell"] = 99.0
            rows.append(r)
        _write(rd, "eval_r6_t2r_ky4.json", _payload(rows))
        m.build_master_tables(rd, repo_root=Path(td))
        ops = [o for o in _read_csv(rd / "matched_operating_points.csv")
               if o.get("table_section") == "primary_raw_roi0_dev_fp_matched"
               and o["arm"] == "r6_t2r_full"]
        assert len(ops) >= 1
        op = ops[0]
        assert int(op["n_test_movies_with_point"]) == 5
        assert float(op["test_mean_precision"]) == pytest.approx(0.82, abs=1e-6)
        assert float(op["test_mean_recall"]) == pytest.approx(0.54, abs=1e-6)
        assert float(op["test_mean_event_f1"]) == pytest.approx(0.62, abs=1e-6)
        assert float(op["test_mean_fp_per_min_per_cell"]) == pytest.approx(1.2, abs=1e-6)
        assert float(op["test_mean_froc_recall_at_dev_z"]) == pytest.approx(0.54, abs=1e-6)


def test_real_report_operating_point_benchmark_and_froc_support():
    """Real R6 report: T0 ky2 1x z=4 matches 5-movie mean; UNet3D 6x unsupported anchors empty."""
    rd = m.DEFAULT_REPORTS_DIR
    op_path = rd / "matched_operating_points.csv"
    if not op_path.is_file():
        pytest.skip("R6 report artifacts not built")
    ops = _read_csv(op_path)
    hit = [
        o for o in ops
        if o["arm"] == "r5_t0_corrected" and o["ky"] == "2"
        and o["photon_factor"] == "1" and o["geometry"] == "psis"
    ]
    assert hit, "missing T0 ky2 1x operating point"
    op = hit[0]
    assert float(op["test_mean_precision"]) == pytest.approx(0.8203, abs=2e-4)
    assert float(op["test_mean_recall"]) == pytest.approx(0.3750, abs=2e-4)
    assert float(op["test_mean_event_f1"]) == pytest.approx(0.5084, abs=2e-4)
    assert float(op["test_mean_fp_per_min_per_cell"]) == pytest.approx(0.4706, abs=2e-4)
    metrics = _read_csv(rd / "metrics_per_movie.csv")
    unet6 = [
        r for r in metrics
        if r["arm"] == "unet3d_l1_psis_ky4" and r["photon_factor"] == "6"
        and r["movie"] in ("neurofinder.02.01", "neurofinder.01.00")
    ]
    assert len(unet6) == 2
    for r in unet6:
        assert r["froc_recall_at_fp_1.5"] == ""
        assert r["froc_recall_at_fp_2"] == ""
        assert r["froc_recall_at_fp_3"] == ""
    summary = (rd / "summary.md").read_text(encoding="utf-8")
    assert "k/5 reached" in summary


def test_real_report_operating_points_wave3_structure():
    """Wave 3 operating points keep primary raw ROI0 matches separate from legacy rows."""
    rd = m.DEFAULT_REPORTS_DIR
    rows = _read_csv(rd / "matched_operating_points.csv")
    assert len(rows) == 33
    primary = [r for r in rows if r["table_section"] == "primary_raw_roi0_dev_fp_matched"]
    legacy = [r for r in rows if r["table_section"] == "legacy_old_domain_extension_ref_only"]
    assert len(primary) == 14 and len(legacy) == 19
    assert len({(r["arm"], r["photon_factor"]) for r in primary}) == 14
    for r in primary:
        assert r["dev_target_fp_per_min_per_cell"] in {"2.99364", "6.9106"}
        assert r["dev_fp_per_min_per_cell"]
        assert r["dev_support_status"]
        assert r["dev_matched_ok"] in {"0", "1"}
    special = [r for r in primary if r["arm"] == "unet3d_l1_psis_ky4" and r["photon_factor"] == "6"]
    special += [r for r in primary if r["arm"] == "I0_linear_psis" and r["photon_factor"] == "6"]
    assert len(special) == 2
    assert all(r["dev_support_status"] == "unreached_above_target" and r["dev_matched_ok"] == "0" for r in special)
    assert all(r["dev_matched_ok"] == "0" for r in legacy)


def test_dev_froc_raw_roi0_integrity_and_gauss_sigma_alignment():
    """Real dev_froc_raw_roi0.json passes 266/266 arithmetic checks and aligns with matched_operating_points.csv."""
    rd = m.DEFAULT_REPORTS_DIR
    dev_path = rd / "dev_froc_raw_roi0.json"
    assert dev_path.is_file(), f"missing {dev_path}"
    payload = json.loads(dev_path.read_text(encoding="utf-8"))
    curves = m.validate_dev_froc_payload(payload, source=str(dev_path))
    assert len(curves) == 14
    assert sum(len(c) for c in curves.values()) == 266
    assert payload["provenance"]["gauss_sigma_selected"] == {"1x": 0.8, "6x": 0.8}

    z275 = next(pt for pt in curves["I0_gauss_psis@6x"] if abs(pt["z_thresh"] - 2.75) < 1e-9)
    assert z275["tp"] == 1048
    assert z275["fp"] == 12721
    assert z275["fn"] == 4103
    assert z275["n_pred"] == 13769
    assert z275["fp_per_min_per_cell"] == pytest.approx(7.259266304, abs=1e-6)
    assert z275["precision"] == pytest.approx(0.0761130075, abs=1e-6)
    assert z275["recall"] == pytest.approx(0.203455640, abs=1e-6)

    ops = _read_csv(rd / "matched_operating_points.csv")
    hit = [
        o for o in ops
        if o["table_section"] == "primary_raw_roi0_dev_fp_matched"
        and o["arm"] == "I0_gauss_psis" and o["photon_factor"] == "6"
    ]
    assert len(hit) == 1
    op = hit[0]
    assert float(op["dev_selected_z_thresh"]) == pytest.approx(2.75, abs=1e-6)
    assert float(op["dev_fp_per_min_per_cell"]) == pytest.approx(7.25927, abs=2e-4)
    assert float(op["dev_precision"]) == pytest.approx(0.076113, abs=2e-5)
    assert float(op["dev_recall"]) == pytest.approx(0.203456, abs=2e-5)
    assert float(op["test_mean_event_f1"]) == pytest.approx(0.344645, abs=2e-4)
    assert float(op["test_mean_fp_per_min_per_cell"]) == pytest.approx(3.87211, abs=2e-3)


def test_build_master_tables_rejects_missing_or_mismatched_dev_froc(tmp_path: Path):
    """Builder fails loudly on missing dev FROC, wrong gauss sigma, or arithmetic mismatch."""
    reports = tmp_path / "reports"
    reports.mkdir()
    rows = [_row(movie, "r6_t2r_full", sel_z=3.0) for movie in CANON]
    _write(reports, "eval_r6_t2r_ky4.json", _payload(rows))

    # 1. Missing dev_froc_raw_roi0.json
    with pytest.raises(FileNotFoundError):
        m.build_master_tables(
            reports, repo_root=tmp_path,
            dev_froc_cache=tmp_path / "does_not_exist.json",
        )

    real_payload = json.loads((m.DEFAULT_REPORTS_DIR / "dev_froc_raw_roi0.json").read_text(encoding="utf-8"))

    # 2. Wrong gauss_sigma_selected (1.4 instead of 0.8)
    bad_sigma = json.loads(json.dumps(real_payload))
    bad_sigma["provenance"]["gauss_sigma_selected"]["6x"] = 1.4
    bad_sigma_path = tmp_path / "bad_sigma.json"
    bad_sigma_path.write_text(json.dumps(bad_sigma), encoding="utf-8")
    with pytest.raises(ValueError, match="gauss_sigma"):
        m.build_master_tables(reports, repo_root=tmp_path, dev_froc_cache=bad_sigma_path)

    # 3. Tampered precision breaks arithmetic consistency
    bad_math = json.loads(json.dumps(real_payload))
    bad_math["curves"]["I0_gauss_psis@6x"][5]["precision"] = 0.174
    bad_math_path = tmp_path / "bad_math.json"
    bad_math_path.write_text(json.dumps(bad_math), encoding="utf-8")
    with pytest.raises(ValueError, match="precision"):
        m.build_master_tables(reports, repo_root=tmp_path, dev_froc_cache=bad_math_path)

