"""Optimisation de la répartition des GRP.

- :mod:`~memodememo.optimization.problem` / :mod:`~memodememo.optimization.variable` :
  encodage générique et hill climbing ;
- :mod:`~memodememo.optimization.enumeration` : énumération des supports + SLSQP ;
- :mod:`~memodememo.optimization.sa` : recuit simulé ;
- :mod:`~memodememo.optimization.neopt` : MINLP (SCIP, branch-and-bound) ;
- :mod:`~memodememo.optimization.minlp` : formulation Pyomo.
"""

from memodememo.optimization.problem import Solution, hill_climb, optimize
from memodememo.optimization.variable import Variable, plot_variable

__all__ = [
    "Solution",
    "Variable",
    "hill_climb",
    "optimize",
    "plot_variable",
]
