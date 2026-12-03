"""Tests for PSIS, Staggered-YZ, Static Grid, I0, and Gaussian null baselines."""

from __future__ import annotations

import numpy as np
import pytest

from spur_mpm.v2.sampling import (
    SamplingSpecV2,
    apply_mask,
    bit_reversed_phases,
    distance_to_observed,
    fit_gaussian_null_sigma,
    generate_mask,
    interpolate_sparse,
)


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 6, 8])
def test_bit_reversed_phases_is_bijection(k: int):
    seq = bit_reversed_phases(k)
    assert len(seq) == k
    assert sorted(seq) == list(range(k))
    if k == 4:
        assert seq == [0, 2, 1, 3]
    if k == 8:
        assert seq == [0, 4, 2, 6, 1, 5, 3, 7]


def test_psis_tyx_full_coverage_in_ky_frames_and_equal_budget():
    for ky in (2, 4, 8):
        spec_psis = SamplingSpecV2(axes="TYX", pattern="psis", ky=ky, kz=1)
        spec_stat = SamplingSpecV2(axes="TYX", pattern="static", ky=ky, kz=1)
        m_psis = generate_mask((24, 32, 16), spec_psis)
        m_stat = generate_mask((24, 32, 16), spec_stat)

        # Identical per-frame scan budget (1 / ky)
        assert np.isclose(m_psis.mean(), 1.0 / ky)
        assert np.isclose(m_stat.mean(), 1.0 / ky)
        for t in range(24):
            assert np.isclose(m_psis[t].mean(), 1.0 / ky)

        # Any consecutive ky frames under PSIS cover 100% of spatial (Y, X)!
        for t0 in range(24 - ky + 1):
            assert m_psis[t0 : t0 + ky].any(axis=0).all()

        # Global phase consistency under axis0_offset
        m_sub = generate_mask((8, 32, 16), spec_psis, axis0_offset=5)
        assert np.array_equal(m_sub, m_psis[5:13])


def test_staggered_yz_beats_static_grid_at_exact_same_25pct_budget():
    spec_stag = SamplingSpecV2(axes="ZYX", pattern="staggered_yz", ky=2, kz=2)
    spec_stat = SamplingSpecV2(axes="ZYX", pattern="static", ky=2, kz=2)
    m_stag = generate_mask((16, 32, 8), spec_stag)
    m_stat = generate_mask((16, 32, 8), spec_stat)

    # Identical 25% observation budget
    assert np.isclose(m_stag.mean(), 0.25)
    assert np.isclose(m_stat.mean(), 0.25)

    # Zero empty Z planes in staggered_yz vs 50% empty Z planes in static
    assert m_stag.any(axis=(1, 2)).all()
    assert not m_stat.any(axis=(1, 2)).all()

    # Grid distance: staggered_yz has max interior distance <= 1.0 vs sqrt(2) for static
    d_stag_grid = distance_to_observed(m_stag, axes="ZYX", sampling_dy_dz=(1.0, 1.0))
    d_stat_grid = distance_to_observed(m_stat, axes="ZYX", sampling_dy_dz=(1.0, 1.0))
    assert d_stag_grid[2:-2, 4:-4, 0].max() <= 1.0 + 1e-6
    assert d_stat_grid[2:-2, 4:-4, 0].max() >= np.sqrt(2.0) - 1e-6

    # Physical 3P spacing (dz=5.0 um, dy=0.98 um): > 2.5x reduction in max hole distance!
    d_stag_um = distance_to_observed(m_stag, axes="ZYX", sampling_dy_dz=(5.0, 0.98))
    d_stat_um = distance_to_observed(m_stat, axes="ZYX", sampling_dy_dz=(5.0, 0.98))
    assert d_stag_um[2:-2, 4:-4, 0].max() < 2.1
    assert d_stat_um[2:-2, 4:-4, 0].max() > 5.0


def test_strict_zyx_vs_tyx_spec_validation():
    with pytest.raises(ValueError):
        SamplingSpecV2(axes="TYX", pattern="psis", ky=4, kz=2)
    with pytest.raises(ValueError):
        SamplingSpecV2(axes="TYX", pattern="staggered_yz", ky=4, kz=1)
    with pytest.raises(ValueError):
        SamplingSpecV2(axes="ZYX", pattern="psis", ky=2, kz=2)


def test_interpolation_and_gaussian_null_baseline():
    rng = np.random.default_rng(0)
    z, h, w = 8, 32, 32
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[None, :, None]
    ref = np.broadcast_to(yy, (z, h, w)).copy()
    noisy = ref + rng.normal(0.0, 0.12, size=ref.shape).astype(np.float32)

    spec = SamplingSpecV2(axes="ZYX", pattern="staggered_yz", ky=2, kz=2)
    mask = generate_mask(ref.shape, spec)
    i0_clean = interpolate_sparse(apply_mask(ref, mask), mask, axes="ZYX")
    # Linear ramp is recovered accurately on interior
    assert np.allclose(i0_clean[:, 4:-4, :], ref[:, 4:-4, :], atol=1e-4)

    # On noisy data, optimal Gaussian smoothing improves over raw noisy I0
    i0_noisy = interpolate_sparse(apply_mask(noisy, mask), mask, axes="ZYX")
    res = fit_gaussian_null_sigma([i0_noisy], [ref], mask_list=[mask])
    assert any(s > 0.0 for s in res["sigma"])
    raw_mse = float(np.mean((i0_noisy[~mask] - ref[~mask]) ** 2))
    assert res["val_mse"] < raw_mse
