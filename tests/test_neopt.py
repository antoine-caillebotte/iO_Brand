"""Tests des optimiseurs MINLP (:mod:`memodememo.optimization.neopt`)."""

import numpy as np

from memodememo import morgensztern
from memodememo.utils.morgensztern import morgensztern_from_beta
from memodememo.optimization.neopt import MorgenszternMINLP, branch_and_bound_exact


def test_morgensztern_from_beta_matches_morgensztern():
    gamma = np.array([30.0, 20.0, 0.0, 0.0, 25.0, 0.0])
    np.testing.assert_allclose(
        morgensztern_from_beta(gamma, grp_ref=150, beta_base=0.15, format_coeff=0.85),
        morgensztern(0.15 * 0.85, 150, 1.0, gamma),
    )


def test_eval_memo_absolute_uses_absolute_grp():
    solver = MorgenszternMINLP(n_weeks=4, verbose=False)
    g = np.array([100.0, 0.0, 100.0, 0.0])
    memo = solver._eval_memo_absolute(g)  # pylint: disable=protected-access
    np.testing.assert_allclose(memo, morgensztern(solver.beta, 1.0, 1.0, g))


def test_outer_approximation_finds_feasible_plan():
    solver = MorgenszternMINLP(n_weeks=6, time_limit=20, verbose=False)
    g_opt, memo_opt = solver.outer_approximation_solve(max_oa_iter=10)
    assert g_opt is not None
    np.testing.assert_allclose(g_opt.sum(), solver.G_total, rtol=1e-6)
    assert memo_opt[-1] >= solver.target_memo - 1e-4


def test_branch_and_bound_finds_feasible_plan():
    g_opt, memo_opt = branch_and_bound_exact(n_weeks=6, target_memo=0.45, verbose=False)
    assert g_opt is not None
    assert memo_opt[-1] >= 0.45 - 1e-4
