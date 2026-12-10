"""Tests des modèles de régression (:mod:`memodememo.utils.models`)."""

import numpy as np
import pandas as pd

from memodememo import OLSModel


def test_ols_recovers_linear_relation():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": rng.uniform(0, 1, 200)})
    y = 2.0 * X["x"].to_numpy() + 1.0 + rng.normal(0, 0.01, 200)
    model = OLSModel(feature_fn=lambda df: df[["x"]]).fit(X, y)
    np.testing.assert_allclose(model.predict(X), y, atol=0.1)
    np.testing.assert_allclose(model.coef_, [2.0], atol=0.05)
