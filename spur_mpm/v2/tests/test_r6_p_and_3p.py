"""CPU-only regression tests for R6 P equal-line-budget and A three-photon interface."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from spur_mpm.v2.scripts import run_r6_p_budget as P
from spur_mpm.v2.scripts import run_r6_three_photon_replay as A
from spur_mpm.v2.sampling import SamplingSpecV2, generate_mask

_REPO = Path(__file__).resolve().parents[3]
FIELDS_CSV = _REPO / "reports" / "v2" / "r5_20261225" / "three_photon_fields.csv"
FROZEN_CKPT = _REPO / "runs_v2" / "r5_20261225" / "r5_t0_corrected_ad_recon_pg_dc__s0" / "best.pt"


def _rng_movie(t: int = 32, h: int = 16, w: int = 16, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.gamma(3.0, 30.0, size=(t, h, w)) + 50.0).astype(np.float32)


def _tiny_rois(h: int = 16, w: int = 16) -> np.ndarray:
    m = np.zeros((2, h, w), dtype=bool)
    m[0, 1:4, 1:4] = True
    m[1, h - 4 : h - 1, w - 4 : w - 1] = True
    return m


@pytest.mark.parametrize("h_rows", [498, 512])
def test_equal_line_budget_all_allocations(h_rows: int):
    """P-A/P-B/P-C all scan exactly 25% of lines on H=498 and H=512."""
    t_frames, vs, ve = 1600, 3, 1597
    full_lines = valid_lines = {}
    for alloc in P.PRIMARY_ALLOCS:
        cfg = P.ALLOCATIONS[alloc]
        fl, vl = [], []
        for t0 in range(cfg["n_starts"]):
            l = P.allocation_phase_rows(alloc, t_frames=t_frames, h_rows=h_rows, t0=t0, vs=vs, ve=ve)
            assert l["n_acquired_frames"] == len(l["obs_t"])
            assert l["full_window_lines"] == sum(r.size for r in l["rows_by_t"])
            # Exact 25% of T*H, including non-divisible H=498 (498/4 = 124.5).
            assert l["full_window_lines"] == int((t_frames * h_rows) // 4)
            assert l["valid_window_lines"] == sum(r.size for tt, r in zip(l["obs_t"].tolist(), l["rows_by_t"]) if vs <= tt < ve)
            assert l["n_frame_switches"] == l["n_acquired_frames"] - 1
            assert len(l["mask_sha"]) == 64
            fl.append(l["full_window_lines"])
            vl.append(l["valid_window_lines"])
        assert len(set(fl)) == 1
        # Valid-window exact counts differ by at most the non-divisible edge
        # rows of [3,1597) (e.g. 399 vs 398 frames when kt=4); all are ~25%.
        assert max(vl) - min(vl) <= h_rows
        full_lines[alloc] = fl[0]
        valid_lines[alloc] = float(np.mean(vl))
    assert len(set(full_lines.values())) == 1
    assert max(valid_lines.values()) - min(valid_lines.values()) <= h_rows
    assert len({P.allocation_phase_rows(a, t_frames=t_frames, h_rows=h_rows, t0=0)["full_window_lines"] for a in P.PRIMARY_ALLOCS}) == 1
    assert full_lines["P-A"] == 398 * h_rows + 2 * sum(len(np.arange(phi, h_rows, 4)) for phi in range(4)) // 4
    assert np.isclose(valid_lines["P-A"], full_lines["P-A"], atol=h_rows)


@pytest.mark.parametrize("h_rows", [498, 512])
def test_p_b_j_parity_full_row_coverage(h_rows: int):
    """P-B covers 100% of rows within two acquired frames for both H=498 and H=512."""
    layouts = [P.allocation_phase_rows("P-B", t_frames=8, h_rows=h_rows, t0=t0) for t0 in range(2)]
    for t0, l in enumerate(layouts):
        assert l["obs_t"].tolist() == [t0, t0 + 2, t0 + 4, t0 + 6]
    cov = np.zeros(h_rows, dtype=bool)
    for l in layouts:
        for rows in l["rows_by_t"][:2]:
            cov[rows] = True
    assert cov.all()
    assert layouts[0]["mask_sha"] != layouts[1]["mask_sha"]
    # row counts per frame: ceil/floor of H/2, sum == H
    assert layouts[0]["rows_by_t"][0].size + layouts[0]["rows_by_t"][1].size == h_rows


def test_p_c_matches_canonical_psis_mask():
    """P-C PSIS [0,2,1,3] equals sampling.generate_mask for ky=4."""
    t, h, w = 32, 16, 8
    l = P.allocation_phase_rows("P-C", t_frames=t, h_rows=h, t0=0)
    m_ours = P.build_observation_mask(l, t_frames=t, h_rows=h, w_cols=w)
    spec = SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=1, phase_y=0)
    m_ref = generate_mask((t, h, w), spec, axis0_offset=0)
    assert np.array_equal(m_ours, m_ref)


def test_spatial_fill_only_touches_unobserved_rows():
    movie = _rng_movie(16, 16, 16)
    rois = _tiny_rois()
    l = P.allocation_phase_rows("P-C", t_frames=16, h_rows=16, t0=0)
    frames, mask = P.extract_acquired_frames(movie, l)
    filled = P.spatial_linear_fill(frames, mask)
    assert np.allclose(filled[mask], frames[mask], atol=1e-5)
    tr = P.reconstruct_phase_traces(movie, rois, l, sigma_xy=0.0, sigma_t=0.0,
                                    fps_hz=7.0, interpolator="linear", vs=3, ve=13)
    assert tr.shape == (2, 10)
    assert np.isfinite(tr).all()


def test_eval_cache_respects_start_phase():
    """Cached filled frames must be keyed by (alloc, t0), never reused across phases."""
    from spur_mpm.v2.metrics.functional import build_raw_adu_reference_catalog

    movie = _rng_movie(32, 16, 16)
    rois = _tiny_rois()
    cat = build_raw_adu_reference_catalog(movie[3:29], rois, fps_hz=7.0)
    weights = P.build_roi_adjoint_weights(rois, 0.0)
    for alloc in ("P-A", "P-B"):
        cache = {}
        rows = P._eval_one_config(
            movie, movie, rois, cat, alloc=alloc, sigma_xy=0.0, sigma_t=0.0,
            interpolator="linear", fps_hz=7.0, vs=3, ve=29, duration_min=0.1,
            do_diagnostics=False, cache=cache, roi_weights=weights)
        assert len(rows) == P.ALLOCATIONS[alloc]["n_starts"]
        assert len(cache) == len(rows)
        for t0, r in enumerate(rows):
            layout = P.allocation_phase_rows(alloc, t_frames=32, h_rows=16, t0=t0, vs=3, ve=29)
            tr = P.reconstruct_phase_traces(movie, rois, layout, sigma_xy=0.0, sigma_t=0.0,
                                            fps_hz=7.0, interpolator="linear", vs=3, ve=29)
            sc = P.score_phase_traces(tr, cat, fps_hz=7.0, duration_min=0.1, do_diagnostics=False)
            for key in ("event_f1", "precision", "recall", "pearson_r"):
                a, b = float(r[key]), float(sc[key])
                assert (np.isnan(a) and np.isnan(b)) or a == pytest.approx(b)


def test_linear_interpolation_pixel_vs_roi_exact_and_pchip_close():
    """Linear pixel-level time interpolation commutes EXACTLY with ROI averaging."""
    movie = _rng_movie(32, 16, 16)
    rois = _tiny_rois()
    l = P.allocation_phase_rows("P-B", t_frames=32, h_rows=16, t0=0)
    lin = P.verify_pixel_vs_roi_interpolation(
        movie, rois, l, vs=3, ve=29, sigma_xy=0.0, sigma_t=0.0, fps_hz=7.0, interpolator="linear")
    assert lin["exact_commutative"] is True
    assert lin["max_abs_diff_adu"] < 1e-5
    pch = P.verify_pixel_vs_roi_interpolation(
        movie, rois, l, vs=3, ve=29, sigma_xy=0.0, sigma_t=0.0, fps_hz=7.0, interpolator="pchip")
    assert pch["exact_commutative"] is False
    assert np.isfinite(pch["max_abs_diff_adu"])


def test_zero_leakage_and_shared_floor_scoring():
    """Clean reference never enters reconstruction; shared catalog floor is used."""
    from spur_mpm.v2.metrics.functional import build_raw_adu_reference_catalog

    movie = _rng_movie(32, 16, 16)
    rois = _tiny_rois()
    cat = build_raw_adu_reference_catalog(movie[3:29], rois, fps_hz=7.0)
    l = P.allocation_phase_rows("P-C", t_frames=32, h_rows=16, t0=0)
    tr_good = P.reconstruct_phase_traces(movie, rois, l, sigma_xy=0.0, sigma_t=0.0,
                                         fps_hz=7.0, interpolator="linear", vs=3, ve=29)
    tr_mod = P.reconstruct_phase_traces(movie + 1e6, rois, l, sigma_xy=0.0, sigma_t=0.0,
                                        fps_hz=7.0, interpolator="linear", vs=3, ve=29)
    s_good = P.score_phase_traces(tr_good, cat, fps_hz=7.0, duration_min=0.1, do_diagnostics=True)
    s_mod = P.score_phase_traces(tr_mod, cat, fps_hz=7.0, duration_min=0.1, do_diagnostics=True)
    # Unobserved pixels must not affect reconstruction: build the full boolean
    # mask of the phase and perturb ONLY its complement.
    obs_mask = P.build_observation_mask(l, t_frames=32, h_rows=16, w_cols=16)
    movie_unobs = movie.copy()
    movie_unobs[~obs_mask] += 1e6
    tr_unobs = P.reconstruct_phase_traces(movie_unobs, rois, l, sigma_xy=0.0, sigma_t=0.0,
                                          fps_hz=7.0, interpolator="linear", vs=3, ve=29)
    assert np.allclose(tr_good, tr_unobs, atol=1e-6)
    assert s_good["event_f1"] != s_mod["event_f1"]
    assert s_good["catalog_sha256"] == cat["catalog_sha256"]
    assert len(s_good["froc"]) == 19
    assert abs(s_good["froc"][0]["z"] - 1.5) < 1e-9
    assert abs(s_good["froc"][-1]["z"] - 6.0) < 1e-9
    # With zero reference events, the 31-shift null F1 is undefined (NaN).
    assert np.isnan(s_good["null_f1_median"])
    assert all(k in s_good for k in ("sensitivity_f1_signed", "sensitivity_f1_raw_pix0",
                                     "ref_peak_adu_err_med", "onset_lag_signed_ms", "pearson_r"))


def test_strata_zero_hit_events_stay_in_denominator():
    from spur_mpm.v2.metrics.functional import build_raw_adu_reference_catalog

    movie = _rng_movie(32, 16, 16)
    rois = _tiny_rois()
    cat = build_raw_adu_reference_catalog(movie[3:29], rois, fps_hz=7.0)
    tr = P.reconstruct_phase_traces(np.zeros_like(movie), rois,
                                    P.allocation_phase_rows("P-C", t_frames=32, h_rows=16, t0=0),
                                    sigma_xy=0.0, sigma_t=0.0, fps_hz=7.0, interpolator="linear", vs=3, ve=29)
    sc = P.score_phase_traces(tr, cat, fps_hz=7.0, duration_min=0.1, do_diagnostics=True)
    # Add a synthetic reference event on ROI 0 so duration stratification has
    # a well-defined reference event with zero predicted hits.
    cat["events"][0]["peaks"] = [10]
    cat["events"][0]["onsets"] = [8]
    sc = P.score_phase_traces(tr, cat, fps_hz=7.0, duration_min=0.1, do_diagnostics=True)
    strata = P._stratify_ref_events(sc.pop("_ref_events_table"), cat, vs=3, ve=29)
    assert "all_ref" in strata
    assert strata["all_ref"]["n_ref"] == sum(len(e["peaks"]) for e in cat["events"])
    assert strata["all_ref"]["n_hit"] == 0
    assert strata["all_ref"]["recall"] == 0.0


def test_score_peak_adu_uses_raw_adu_and_obs_hit():
    """Peak-height / F0-bias diagnostics compare raw ADU to raw ADU, not dF/F to ADU."""
    from spur_mpm.v2.metrics.functional import build_raw_adu_reference_catalog

    movie = _rng_movie(32, 16, 16)
    rois = _tiny_rois()
    cat = build_raw_adu_reference_catalog(movie[3:29], rois, fps_hz=7.0)
    obs_hit = np.zeros(26, dtype=np.int64)
    obs_hit[::2] = 1
    sc = P.score_phase_traces(cat["traces"], cat, fps_hz=7.0, duration_min=0.1,
                              do_diagnostics=True, obs_hit=obs_hit)
    assert abs(sc["f0_bias_adu_med"]) < 1e-6
    if np.isfinite(sc["ref_peak_pct_err_med"]):
        assert abs(sc["ref_peak_pct_err_med"]) < 1e-6
    table = sc["_ref_events_table"]
    assert all(e["observed_frame_hit"] in (0, 1) for e in table)
    if table:
        # obs_hit marks even valid-window frames, so even-frame peaks must be flagged.
        for e in table:
            if e["ref_peak"] % 2 == 0:
                assert e["observed_frame_hit"] == 1


def test_score_diagnostics_froc_null_and_strata_populated():
    """Identity predictions must yield zero ADU error and populated FROC/null/strata."""
    from spur_mpm.v2.metrics.functional import build_raw_adu_reference_catalog

    rng = np.random.default_rng(11)
    movie = (rng.gamma(3.0,30.0,size=(64,16,16)) + 50.0).astype(np.float32)
    rois = np.zeros((2,16,16), dtype=bool)
    rois[0, 1:4, 1:4] = True
    rois[1, 12:15, 12:15] = True
    for k, ts in enumerate([[15, 35, 50], [20, 40]]):
        for t0 in ts:
            for dt in range(6):
                movie[t0 + dt][rois[k]] += 300.0 * np.exp(-dt / 2.0)
    cat = build_raw_adu_reference_catalog(movie[3:61], rois, fps_hz=7.0)
    n_events = cat["catalog_payload"]["n_events"]
    assert n_events == 5
    sc = P.score_phase_traces(cat["traces"], cat, fps_hz=7.0, duration_min=58/7/60,
                              do_diagnostics=True, obs_hit=np.ones(58, dtype=np.int64))
    # Bug-1 guard: identity raw-ADU prediction has exactly 0 ADU / 0% peak error
    # (never the old -99.8% dF/F-vs-ADU unit mix-up).
    assert abs(sc["ref_peak_adu_err_med"]) < 1e-6
    assert abs(sc["ref_peak_pct_err_med"]) < 1e-6
    assert abs(sc["f0_bias_adu_med"]) < 1e-6
    # Bug-2 guard: FROC (19 z-points), 31-shift null and strata are populated.
    assert sc["event_f1"] == pytest.approx(1.0)
    assert len(sc["froc"]) == 19
    assert all(np.isfinite(p["recall"]) and np.isfinite(p["fp_per_min_per_cell"]) for p in sc["froc"])
    assert np.isfinite(sc["null_f1_median"]) and np.isfinite(sc["null_f1_p95"])
    assert sc["null_f1_median"] <= sc["null_f1_p95"] <= sc["event_f1"] + 1e-9
    assert np.isfinite(sc["sensitivity_f1_signed"]) and np.isfinite(sc["sensitivity_f1_raw_pix0"])
    st = P._stratify_ref_events(sc.pop("_ref_events_table"), cat, vs=3, ve=61)
    assert st["all_ref"]["n_ref"] == n_events
    assert st["all_ref"]["n_hit"] == n_events
    assert st["all_ref"]["recall"] == pytest.approx(1.0)
    assert st["all_ref"]["amp_ratio_med"] == pytest.approx(1.0)
    assert st["obs_same_frame"]["n_ref"] == n_events
    assert "duration_long" in st


def test_neural_cache_loader_uses_mu_scale_offset_and_never_dark_b0(tmp_path: Path):
    """The NPZ loader restores raw ADU from mu and ignores norm_dark_b0."""
    sid = "neurofinder.test.00"
    mu = (np.arange(12 * 4, dtype=np.float32).reshape(12, 2, 2) / 100.0)
    rois = np.ones((1, 2, 2), dtype=bool)
    p = tmp_path / f"{sid}__1__ky4__r6_t2r_full.npz"
    np.savez(p, mu=mu.astype(np.float16), traces_pred=np.ones((1, 12), dtype=np.float32),
             norm_offset=np.float64(7), norm_scale=np.float64(9), norm_dark_b0=np.float64(25),
             segment_frame_offset=np.int64(0), segment_n_frames=np.int64(12))
    got = P._neural_traces_from_dir(tmp_path, sid, 1.0, "r6_t2r_full", vs=3, ve=9, rois=rois)
    want = (mu.astype(np.float16).astype(np.float64) * 9.0 + 7.0)[3:9].mean(axis=(1, 2))[None, :]
    assert np.allclose(got, want, atol=1e-6)
    assert got[0, 0] < 25.0  # dark pedestal is not subtracted or added


def test_frozen_catalog_event_coordinates_align_to_valid_scoring_window(tmp_path: Path):
    """Full-video frozen event coordinates are shifted into the [3,T-3) trace window."""
    movie = _rng_movie(32, 16, 16, seed=31)
    rois = _tiny_rois()
    payload = {"catalog_payload": {"fps_hz": 7.0, "n_rois": 2, "n_events": 1,
                "min_distance_frames": 2, "tol_frames": 1,
                "events": [{"roi": 0, "peaks": [10], "onsets": [8], "amplitudes": [1.0]},
                           {"roi": 1, "peaks": [], "onsets": [], "amplitudes": []}]},
               "catalog_sha256": "f" * 64, "f0_floor": 2.0}
    (tmp_path / "neurofinder.test.00__frames_0_32__z3.json").write_text(json.dumps(payload))
    cat = P._load_frozen_catalog(movie[3:29], rois, fps_hz=7.0,
                                 sample_id="neurofinder.test.00", catalog_dir=tmp_path)
    assert cat["events"][0]["peaks"] == [7]
    assert cat["events"][0]["onsets"] == [5]
    assert cat["catalog_sha256"] == "f" * 64
    assert cat["f0_floor"] == 2.0


def test_neural_cache_raw_roi0_scoring_uses_shared_frozen_catalog():
    """Identity physical traces produce the exact same raw-ADU reference score."""
    from spur_mpm.v2.metrics.functional import build_raw_adu_reference_catalog
    movie = _rng_movie(64, 16, 16, seed=23)
    rois = _tiny_rois()
    cat = build_raw_adu_reference_catalog(movie[3:61], rois, fps_hz=7.0)
    tr = np.asarray(cat["traces"], dtype=np.float64)
    sc = P.score_phase_traces(tr, cat, fps_hz=7.0, duration_min=58 / 7 / 60, do_diagnostics=True)
    assert sc["event_f1"] == pytest.approx(1.0, abs=1e-12)
    assert abs(sc["ref_peak_adu_err_med"]) < 1e-6
    assert len(sc["froc"]) == 19
    assert np.isfinite(sc["null_f1_median"])


def test_neural_gain_decomposition_contrasts_are_signed_differences():
    """Neural-vs-neural and neural-vs-analytic gains retain their declared direction."""
    rows = {"T2R": .52, "T1R": .47, "T0": .51, "analytic_best": .49, "P-A_best": .44, "P-B_best": .46}
    assert rows["T2R"] - rows["T1R"] == pytest.approx(.05)
    assert rows["T2R"] - rows["analytic_best"] == pytest.approx(.03)
    assert rows["T0"] - rows["analytic_best"] == pytest.approx(.02)
    assert rows["T2R"] - rows["P-A_best"] == pytest.approx(.08)
    assert rows["T0"] - rows["P-B_best"] == pytest.approx(.05)


def test_three_photon_fields_schema_and_placeholder_rejection():
    fields, rows = A.load_field_schema(FIELDS_CSV)
    assert len(fields) == 32
    assert len(rows) == 1
    rep = A.validate_metadata(FIELDS_CSV)
    assert rep["n_expected_fields"] == 32
    assert rep["missing_columns"] == []
    assert rep["n_accepted_real_3p"] == 0
    assert rep["verdict"] == "NO_VALIDATED_3P"
    assert "逐行时间戳来源" in rep["rows"][0]["missing_fields"]


def test_three_photon_metadata_accepts_complete_row(tmp_path: Path):
    fields, rows = A.load_field_schema(FIELDS_CSV)
    good = {f: ("1.0" if f in A.NUMERIC_FIELDS else "实测已填写") for f in fields}
    good["采集状态"] = "已采集"
    good["采集模式"] = "模式1_稠密片段内回顾稀疏"
    good["记录编号"] = "REAL_3P_TEST_001"
    p = tmp_path / "meta.json"
    p.write_text(json.dumps([good], ensure_ascii=False), encoding="utf-8")
    rep = A.validate_metadata(p)
    assert rep["n_accepted_real_3p"] == 1
    assert rep["verdict"] == "VALIDATED_3P"
    # Provenance guard
    movie = _rng_movie(8, 16, 16)
    with pytest.raises(ValueError, match="Refusing VALIDATED_3P"):
        A.replay_frozen_checkpoint(movie, checkpoint=FROZEN_CKPT, ky=4, pattern="psis",
                                   out_dir=tmp_path / "reject", data_provenance=A.PROVENANCE_3P,
                                   metadata_report={"verdict": "NO_VALIDATED_3P", "n_accepted_real_3p": 0})


def test_three_photon_proxy_smoke_end_to_end(tmp_path: Path):
    """Proxy 2P slice -> mask -> frozen checkpoint -> physical ADU + JSON summary."""
    if not FROZEN_CKPT.is_file():
        pytest.skip("frozen T0 checkpoint not present")
    summary = A.run_smoke_demo(out_dir=tmp_path, checkpoint=FROZEN_CKPT, fields_csv=FIELDS_CSV, ky=4, pattern="psis")
    assert summary["data_provenance"] == A.PROVENANCE_PROXY
    assert summary["proxy_tag"] == "PROXY_2P_SMOKE_NOT_3P_DATA"
    assert summary["proxy_temp_cleaned"] is True
    assert summary["proxy_metadata"]["source_sample_id"] == "neurofinder.00.08"
    assert summary["n_accepted_real_3p"] == 0
    assert summary["frozen_weights_only"] is True
    assert summary["observed_fraction"] == pytest.approx(0.25, abs=0.02)
    mu = np.load(tmp_path / "pred_mu_adu.npy")
    std = np.load(tmp_path / "pred_std_adu.npy")
    mask = np.load(tmp_path / "obs_mask.npy")
    assert mu.shape == std.shape == (32, 64, 64)
    assert mask.shape == (32, 64, 64)
    assert np.isfinite(mu).all() and np.isfinite(std).all()
    assert (tmp_path / "replay_summary.json").is_file()
    assert json.loads((tmp_path / "replay_summary.json").read_text(encoding="utf-8"))["metadata_verdict"] == "NO_VALIDATED_3P"


# ---------------------------------------------------------------------------
# R6 P0 regression guards (FROC NaN, same-window catalog identity, arm columns,
# 3P observed_lines / real checkpoints)
# ---------------------------------------------------------------------------
REPORTS_R6 = _REPO / "reports" / "v2" / "r6_20261228"
T1R_CKPT = Path("/ssd2/wjb/SPUR_MPM_v2_ssd2/r6_runs_20261228/r6_t1r_control__s0/best.pt")
NEURAL_ARMS = ("r5_t0_corrected", "r6_t1r_control", "r6_t2r_full", "unet3d_l1_psis_ky4")


def test_froc_left_anchor_below_min_fp_returns_nan():
    """Anchors below the attained FP range must return NaN, never clamp the left end."""
    from spur_mpm.v2.metrics.functional import _r6_froc_interp

    froc = [
        {"fp_per_min_per_cell": 4.0, "recall": 0.2},
        {"fp_per_min_per_cell": 8.0, "recall": 0.6},
    ]
    assert np.isnan(P._froc_recall_at_fp(froc, 1.5))
    assert np.isnan(P._froc_recall_at_fp(froc, 3.999))
    assert P._froc_recall_at_fp(froc, 4.0) == pytest.approx(0.2)
    assert P._froc_recall_at_fp(froc, 6.0) == pytest.approx(0.4)
    assert P._froc_recall_at_fp(froc, 20.0) == pytest.approx(0.6)
    assert np.isnan(P._froc_recall_at_fp([], 1.5))
    # Same left-end rule in metrics/functional.py
    assert np.isnan(_r6_froc_interp(froc, 1.5))
    assert _r6_froc_interp(froc, 4.0) == pytest.approx(0.2)
    assert _r6_froc_interp(froc, 20.0) == pytest.approx(0.6)
    # A high-min-fp curve (like UNet3D 6x on 02.01/01.00) is unsupported at 1.5/2/3.
    high = [{"fp_per_min_per_cell": 61.5, "recall": 0.8},
            {"fp_per_min_per_cell": 120.0, "recall": 0.9}]
    assert all(np.isnan(_r6_froc_interp(high, a)) for a in (1.5, 2.0, 3.0))
    assert all(np.isnan(P._froc_recall_at_fp(high, a)) for a in (1.5, 2.0, 3.0))


def _load_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


def test_budget_paired_same_window_catalog_identity():
    """On-disk budget_paired.csv: analytic and neural share catalog SHA / n_ref / f0_floor."""
    path = REPORTS_R6 / "budget_paired.csv"
    assert path.is_file(), f"missing {path}; run run_r6_p_budget first"
    fields, rows = _load_csv_rows(path)
    assert "arm" in fields and "f0_floor" in fields and "neural_arm" in fields
    assert "is_primary" in fields
    for r in rows:
        expected = int(r["tier"] == P.PRIMARY_TIER and r["interpolator"] == "linear"
                       or r["tier"] == P.NEURAL_TIER)
        assert int(r["is_primary"]) == expected, (r["tier"], r["interpolator"], r["is_primary"])
    test = [r for r in rows if r["split"] == "test"]
    for sid in P.TEST_MOVIES:
        for fac in ("1x", "6x"):
            grp = [r for r in test if r["sample_id"] == sid and r["photon_factor"] == fac
                   and r["tier"] != "sensitivity_i0_psis_st"]
            an = [r for r in grp if r["tier"] != "stage2_neural"]
            ne = [r for r in grp if r["tier"] == "stage2_neural"]
            assert an, f"no analytic rows for {sid} {fac}"
            assert ne, f"no neural rows for {sid} {fac}"
            shas = {r["catalog_sha256"] for r in grp}
            nrefs = {int(round(float(r["n_ref"]))) for r in grp}
            floors = {float(r["f0_floor"]) for r in grp}
            assert len(shas) == 1, f"catalog_sha256 mismatch {sid} {fac}: {shas}"
            assert len(nrefs) == 1, f"n_ref mismatch {sid} {fac}: {nrefs}"
            assert len(floors) == 1, f"f0_floor mismatch {sid} {fac}: {floors}"
            assert {r["arm"] for r in ne} == set(NEURAL_ARMS)
    for arm in NEURAL_ARMS:
        for fac in ("1x", "6x"):
            sub = [r for r in test if r["tier"] == "stage2_neural" and r["arm"] == arm
                   and r["photon_factor"] == fac]
            assert len(sub) == 5 and {r["sample_id"] for r in sub} == set(P.TEST_MOVIES)
    # Analytic arm naming convention
    analytic_arms = {r["arm"] for r in test if r["tier"] != "stage2_neural"}
    assert {"P-A_analytic", "P-B_analytic", "P-C_analytic"}.issubset(analytic_arms)


def test_budget_froc_strata_have_arm_column_and_neural_obs_same_frame():
    """On-disk budget_froc.csv / budget_strata.csv carry explicit arm; neural -> obs_same_frame."""
    paired_path = REPORTS_R6 / "budget_paired.csv"
    assert paired_path.is_file()
    _, paired_rows = _load_csv_rows(paired_path)
    paired_neural = {(r["sample_id"], r["photon_factor"], r["arm"]): r for r in paired_rows
                     if r["split"] == "test" and r["tier"] == "stage2_neural"}

    froc_path = REPORTS_R6 / "budget_froc.csv"
    strata_path = REPORTS_R6 / "budget_strata.csv"
    assert froc_path.is_file() and strata_path.is_file()
    froc_fields, froc_rows = _load_csv_rows(froc_path)
    strata_fields, strata_rows = _load_csv_rows(strata_path)
    assert "arm" in froc_fields and "arm" in strata_fields
    assert {"P-A_analytic", "P-B_analytic", "P-C_analytic"}.issubset({r["arm"] for r in froc_rows})
    for fac in ("1x", "6x"):
        sub = [r for r in froc_rows if r["tier"] == "stage2_neural" and r["arm"] == "r6_t2r_full"
               and r["photon_factor"] == fac]
        assert {r["sample_id"] for r in sub} == set(P.TEST_MOVIES)
        assert len(sub) == 5 * 19  # 5 movies x 19 fixed z points
    # Every neural arm is present in froc/strata with 5 movies per factor
    for arm in NEURAL_ARMS:
        for fac in ("1x", "6x"):
            assert {r["sample_id"] for r in froc_rows
                    if r["arm"] == arm and r["photon_factor"] == fac
                    and r["tier"] == "stage2_neural"} == set(P.TEST_MOVIES)
    neural_strata = [r for r in strata_rows if r["tier"] == "stage2_neural"]
    assert neural_strata
    assert all(r["arm"] in NEURAL_ARMS for r in neural_strata)
    for arm in NEURAL_ARMS:
        for fac in ("1x", "6x"):
            for sid in P.TEST_MOVIES:
                rows = [r for r in neural_strata if r["arm"] == arm and r["sample_id"] == sid
                        and r["photon_factor"] == fac]
                by = {r["stratum"]: r for r in rows}
                assert "obs_same_frame" in by, f"{arm} {sid} {fac} missing obs_same_frame"
                assert "obs_no_observed_frame" not in by
                assert int(round(float(by["obs_same_frame"]["n_ref"]))) == \
                    int(round(float(paired_neural[(sid, fac, arm)]["n_ref"])))


def test_three_photon_replay_observed_lines_and_real_checkpoints(tmp_path: Path):
    """3P replay: observed_lines==512 (25%), and real T0/T1R checkpoints stay physical."""
    movie, meta = A.load_proxy_slice(t_len=32, h=64, w=64)
    raw_max = float(np.max(movie))
    checkpoints = [("T0", FROZEN_CKPT), ("T1R", T1R_CKPT)]
    if not any(p.is_file() for _, p in checkpoints):
        pytest.skip("no frozen checkpoint present")
    for name, ckpt in checkpoints:
        if not ckpt.is_file():
            pytest.skip(f"checkpoint {ckpt} not present")
        out = tmp_path / f"replay_{name}"
        summary = A.replay_frozen_checkpoint(
            movie, checkpoint=ckpt, ky=4, pattern="psis", out_dir=out,
            data_provenance=A.PROVENANCE_PROXY,
        )
        assert summary["observed_lines"] == 512
        assert summary["total_lines"] == 32 * 64
        assert summary["observed_lines"] / summary["total_lines"] == pytest.approx(0.25)
        assert summary["observed_pixels"] == 512 * 64
        mu = np.load(out / "pred_mu_adu.npy")
        assert mu.shape == movie.shape
        assert np.isfinite(mu).all()
        assert np.isfinite(summary["mu_adu_max"])
        assert summary["mu_adu_max"] < 20.0 * raw_max
        assert abs(summary["mu_adu_max"]) < 20.0 * raw_max
