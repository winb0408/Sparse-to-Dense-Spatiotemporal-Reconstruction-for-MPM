"""The prior's *operator* is a config choice, and it is recorded.

E027 asks whether the physics channel helps. That question is only answerable if
the candidate fed to the physics branch is the candidate the experiment claims:
"fill the holes, then deconvolve" and "solve the masked problem" are different
operators, and on a 75 %-missing real volume they differ by a factor of two in
missing-region MAE (+80 % vs +5 % for the same literature kernel).

These tests pin that the choice exists, that it reaches the features (not just
`x0`), that it is written into the metadata, and that the default is unchanged.
"""

from __future__ import annotations

import pytest
import torch

from spur_mpm.physics.prior import physics_prior, resolve_prior_mode
from spur_mpm.physics.psf import PSFConfig

PAPER = PSFConfig(0.36946, 1.9494, 0.98, 5.0)
SOURCE = "literature_bead_fwhm_gaussian"


def _item():
    torch.manual_seed(0)
    y = torch.rand(3, 16, 16)
    mask = torch.zeros(3, 16, 16, dtype=torch.bool)
    mask[1] = True                      # one measured plane: worst case for fills
    return y, mask


def test_the_default_operator_is_the_historical_one():
    y, m = _item()
    out = physics_prior(y, m, PAPER, 0.01, SOURCE)
    assert out["metadata"]["prior_mode"] == "wiener"
    assert "fill first" in out["metadata"]["operator"]


def test_a_mask_aware_mode_changes_the_candidate_and_says_so():
    y, m = _item()
    hist = physics_prior(y, m, PAPER, 0.01, SOURCE)
    itdc = physics_prior(y, m, PAPER, 0.01, SOURCE, mode="iterdc:0.01:8")

    assert itdc["metadata"]["prior_mode"] == "iterdc:0.01:8"
    assert "mask-aware" in itdc["metadata"]["operator"]
    # The two candidates must differ: if they did not, the knob would be a lie.
    assert float((hist["wiener"] - itdc["wiener"]).abs().max()) > 1e-3
    # I0 is the same in both: only the second candidate's operator changed.
    assert torch.equal(hist["interp"], itdc["interp"])


def test_the_control_still_sees_no_physics_under_either_operator():
    """u_physics is derived from W0, so it must follow the same operator."""
    y, m = _item()
    for mode in ("wiener", "iterdc:0.01:8"):
        out = physics_prior(y, m, PAPER, 0.01, SOURCE, mode=mode)
        assert bool(out["u_physics"].any()), (
            f"{mode}: a non-identity kernel with no disagreement map would make "
            "the control's zero indistinguishable from an empty prior")


def test_an_identity_prior_is_zero_under_both_operators():
    y, m = _item()
    ident = PSFConfig(0.0, 0.0, 0.98, 5.0)
    for mode in ("wiener", "iterdc:0.01:8"):
        out = physics_prior(y, m, ident, 0.01, None, mode=mode)
        assert torch.equal(out["wiener"], out["interp"])
        assert not bool(out["u_physics"].any())


def test_the_config_override_wins_and_absent_keeps_the_arm_default():
    class Arm:
        warm_start = "wiener_fill_all"

    assert resolve_prior_mode({}, Arm()) == "wiener_fill_all"
    assert resolve_prior_mode({"physics": {"prior_mode": None}}, Arm()) == \
        "wiener_fill_all"
    assert resolve_prior_mode({"physics": {"prior_mode": "iterdc:0.01:8"}},
                               Arm()) == "iterdc:0.01:8"


def test_an_unknown_mode_is_refused_rather_than_silently_ignored():
    y, m = _item()
    with pytest.raises(ValueError, match="unknown warm-start mode"):
        physics_prior(y, m, PAPER, 0.01, SOURCE, mode="magic")
