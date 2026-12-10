"""Tests du recuit simulé (:mod:`memodememo.optimization.sa`)."""

import numpy as np

from memodememo.optimization.sa import (
    SADiscreteState,
    SAState,
    cost_discrete,
    discrete_levels,
    mutate,
    mutate_discrete,
    simulated_annealing,
    simulated_annealing_discrete,
)
from memodememo.utils.support import Context


def test_sa_state_to_gamma_sums_to_one():
    state = SAState(np.array([1, 0, 1, 1]), np.array([0.2, 0.0, 0.5, 0.3]))
    gamma = state.to_gamma()
    assert gamma[1] == 0
    np.testing.assert_allclose(gamma.sum(), 1.0)


def test_mutate_keeps_shape():
    rng = np.random.default_rng(0)
    state = SAState(np.array([1, 0, 1, 0]), np.array([0.5, 0.0, 0.5, 0.0]))
    for _ in range(50):
        state = mutate(state, rng)
        assert state.z.shape == state.alpha.shape == (4,)
        assert state.n_active >= 1


def test_simulated_annealing_runs():
    result = simulated_annealing(n_weeks=6, n_iter=300, n_active_init=3, verbose=False)
    assert result.gamma_opt.shape == result.memo_opt.shape == (6,)
    np.testing.assert_allclose(result.gamma_opt.sum(), 1.0)
    assert result.best_cost <= result.cost_history[0]


# ── Recuit simulé discret ───────────────────────────────────────────────────


def test_discrete_levels_sorted_with_zero():
    ctx = Context(authorized_grp=[220, 90, 450])
    levels = discrete_levels(ctx)
    np.testing.assert_allclose(levels * ctx.grp_budget, [0, 90, 220, 450])


def test_mutate_discrete_stays_on_grid_and_within_budget():
    ctx = Context()
    levels = discrete_levels(ctx)
    rng = np.random.default_rng(0)
    state = SADiscreteState(np.array([1, 0, 2, 0, 0, 3, 0, 0, 0, 0, 0, 0]))
    for _ in range(500):
        state = mutate_discrete(state, rng, levels)
        gamma = state.to_gamma(levels)
        assert np.isin(gamma, levels).all()
        assert gamma.sum() <= 1.0 + 1e-9
        assert state.n_active >= 1


def test_cost_discrete_time_term_is_scale_invariant():
    memo = np.zeros(4)
    kwargs = {
        "target_memo": 0.5,
        "penalty_exp": 2.0,
        "lambda_time": 1.0,
        "lambda_under": 0.0,
        "lambda_speed": 0.0,
    }
    gamma = np.array([0.2, 0.1, 0.0, 0.0])
    np.testing.assert_allclose(
        cost_discrete(gamma, memo, **kwargs), cost_discrete(2 * gamma, memo, **kwargs)
    )


def test_simulated_annealing_discrete_runs():
    ctx = Context(total_periode=6)
    result = simulated_annealing_discrete(ctx, n_iter=500, verbose=False)
    levels = discrete_levels(ctx)
    assert result.gamma_opt.shape == result.memo_opt.shape == (6,)
    assert np.isin(result.gamma_opt, levels).all()
    assert result.gamma_opt.sum() <= 1.0 + 1e-9
    assert result.best_cost <= result.cost_history[0]


def test_cost_discrete_over_penalty():
    gamma = np.array([0.5, 0.0, 0.0])
    memo = np.array([0.9, 0.7, 0.5])
    kwargs = {
        "target_memo": 0.5,
        "penalty_exp": 2.0,
        "lambda_time": 0.0,
        "lambda_under": 0.0,
        "lambda_speed": 0.0,
    }
    assert cost_discrete(gamma, memo, **kwargs) == 0.0
    np.testing.assert_allclose(
        cost_discrete(gamma, memo, upper_memo=0.6, lambda_over=10.0, **kwargs),
        10.0 * (0.3**2 + 0.1**2),
    )


def test_simulated_annealing_discrete_respects_upper_bound():
    ctx = Context()
    result = simulated_annealing_discrete(
        ctx, n_iter=20_000, lambda_over=1_000.0, verbose=False
    )
    upper = ctx.memorization_objective + ctx.tolerance
    assert result.memo_opt.max() <= upper + 1e-9
