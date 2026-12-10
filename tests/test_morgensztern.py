"""Tests du modèle de Morgensztern (:mod:`memodememo.utils.morgensztern`)."""

import numpy as np

from memodememo import Context, morgensztern


def test_morgensztern_shape_and_range():
    gamma = np.array([50, 50, 0, 0, 100])
    scores = morgensztern(0.1, 200.0, 0.8, gamma)
    assert scores.shape == gamma.shape
    assert np.all((scores >= 0) & (scores <= 1))


def test_no_contact_means_no_memorization():
    scores = morgensztern(0.1, 200.0, 0.8, np.zeros(4))
    assert np.all(scores == 0)


def test_context_morgensztern_matches_function():
    context = Context()
    gamma = np.array([0.1, 0.1, 0.0, 0.05])
    expected = morgensztern(
        beta_adjusted=context.beta_adjusted,
        grp=context.grp_budget,
        coverage=context.coverage,
        gamma=gamma,
    )
    np.testing.assert_allclose(context.morgensztern(gamma), expected)
    np.testing.assert_allclose(context.get_morgensztern_fct()(gamma), expected)
