"""Tests du problème d'optimisation générique (:mod:`memodememo.optimization.problem`)."""

import numpy as np

from memodememo import Solution, Variable, hill_climb, optimize


class _Ones(Solution):
    """Maximise le nombre de 1 dans un vecteur booléen."""

    @property
    def is_feasible(self) -> bool:
        return True

    def finish(self):
        pass


def _objective(x):
    return float(x.values["mask"].value.sum())


def test_variable_bool_neighbours():
    var = Variable(value=np.array([0, 1, 0]), within="bool")
    assert len(var.neighbours()) == 3


def test_optimize_improves_objective():
    x0 = _Ones(
        values={"mask": Variable(np.zeros(5, dtype=int), "bool")}, miscellaneous={}
    )
    best, _ = optimize(_objective, {}, x0, n_restarts=20, seed=0)
    assert _objective(best) > 0
    assert best["score"] == _objective(best)


def test_hill_climb_reaches_local_optimum():
    x0 = _Ones(
        values={"mask": Variable(np.zeros(6, dtype=int), "bool")}, miscellaneous={}
    )
    _, score, _ = hill_climb(x0, _objective)
    assert score == 6  # plusieurs pas d'amélioration, pas un seul


def test_bounded_int_neighbours_are_distinct():
    var = Variable(
        value=np.array([2, 0]), within="bounded_int", lower_bound=0, upper_bound=3
    )
    values = sorted(tuple(n.value) for n in var.neighbours())
    assert values == [(1, 0), (2, 1), (3, 0)]
