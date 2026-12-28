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
            assert l["n_frame_switches"] == (l["n_acquired_frames"] - 1 if cfg["ky"] > 1 else 0)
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
