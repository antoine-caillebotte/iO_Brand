"""Public API for the memodememo package.

- :mod:`memodememo.utils` : code utilitaire (modèle de Morgensztern, campagnes,
  modèles de régression, tracés) ;
- :mod:`memodememo.optimization` : optimiseurs de la répartition des GRP.
"""

from memodememo.optimization import (
    Solution,
    Variable,
    hill_climb,
    optimize,
    plot_variable,
)
from memodememo.utils import (
    AUTHORIZED_GRP,
    FORMAT_COEFFICIENTS,
    Campaign,
    Context,
    MixedEffectsModel,
    OLSModel,
    OptimizeCampaign,
    PiecewiseModel,
    morgensztern,
    morgensztern_from_beta,
    poly_basis,
    power_basis,
)

__all__ = [
    "AUTHORIZED_GRP",
    "FORMAT_COEFFICIENTS",
    "Campaign",
    "Context",
    "MixedEffectsModel",
    "OLSModel",
    "OptimizeCampaign",
    "PiecewiseModel",
    "Solution",
    "Variable",
    "hill_climb",
    "morgensztern",
    "morgensztern_from_beta",
    "optimize",
    "plot_variable",
    "poly_basis",
    "power_basis",
]
