"""Tests des objets de campagne (:mod:`memodememo.utils.support`)."""

import numpy as np
import pytest

from memodememo import Campaign, Context, OptimizeCampaign


def test_invalid_format_raises():
    with pytest.raises(ValueError):
        Context(format=15)


def test_decode_gamma():
    context = Context()
    np.testing.assert_allclose(
        context.decode_gamma([0, 2]),
        [context.authorized_gamma[0], context.authorized_gamma[2]],
    )


def test_snap_to_allowed_gamma():
    context = Context()
    snapped = context.snap_to_allowed_gamma(np.array([0.001, 0.2]))
    assert set(snapped).issubset(context.authorized_gamma)


def test_campaign_pads_to_total_periode():
    context = Context(total_periode=8)
    campaign = Campaign(context, grp=np.array([270, 0, 180]))
    assert len(campaign.grp) == 8
    assert len(campaign.memorization) == 8


def test_optimize_campaign_feasibility_is_bool():
    context = Context()
    opt = OptimizeCampaign(Campaign(context, np.array([270, 180])), integral=0.0)
    assert opt.is_feasible in (True, False)
