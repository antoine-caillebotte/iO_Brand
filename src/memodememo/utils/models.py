"""Scikit-learn compatible regression models with in-sample diagnostics.

Provides `OLSModel` (OLS with hand-computed coefficient inference),
`MixedEffectsModel` (random intercept/slope per group, via statsmodels'
`MixedLM`) and `PiecewiseModel` (a single linear fit on a truncated-power
design, continuous at a knot), plus the `poly_basis` / `power_basis` helpers
used as `PiecewiseModel`'s "after k" basis.

All estimators follow the scikit-learn convention: `__init__` only stores
hyperparameters and fitted attributes (trailing underscore) are set in `fit`.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.utils.validation import check_array, check_is_fitted
from statsmodels.regression.mixed_linear_model import MixedLM


class OLSModel(BaseEstimator, RegressorMixin):
    """OLS regression on `feature_fn(X)`, with coefficient inference (std err, t,
    p-value) computed by hand -- sklearn's `LinearRegression` doesn't provide it,
    but the algebra is the classical OLS result: Var(beta_hat) = sigma^2 (X'X)^-1.

    Mirrors `PiecewiseModel`: `__init__` only stores hyperparameters (so
    `get_params`/`set_params`/`clone`/`GridSearchCV` all work), `fit(X, y)` does
    the work.

    Parameters
    ----------
    feature_fn : Callable[[pd.DataFrame], pd.DataFrame]
        Builds the design matrix from the `pd.DataFrame` X,
        since the whole point is that `feature_fn` can pull in extra covariates
        or interactions, not just hand over a single column of numbers.
    fit_intercept : bool, default True

    Attributes (set by `fit`)
    -------------------------
    coef_, intercept_ : the fitted `LinearRegression`'s, proxied through.
    fittedvalues_, rsquared_, aic_ : in-sample diagnostics on the data passed
        to `fit` -- score held-out data separately (e.g. via `r2_score` on
        `.predict(test_X)`) rather than reading these as a test metric.
    summary_ : DataFrame of coef / std_err / t / p_value per feature.
    """

    # Fitted attributes (trailing underscore) are set in `fit`, following the
    # scikit-learn convention: `__init__` only stores hyperparameters, and
    # `check_is_fitted(self, "model_")` relies on `model_` not existing before `fit`.
    # pylint: disable=attribute-defined-outside-init

    def __init__(
        self,
        feature_fn: Callable[[pd.DataFrame], pd.DataFrame],
        fit_intercept: bool = True,
    ):
        self.feature_fn = feature_fn
        self.fit_intercept = fit_intercept

    def fit(self, X, y) -> "OLSModel":
        """Fit the OLS model on `feature_fn(X)` and compute in-sample diagnostics.

        Sets `model_`, `n_features_in_`, `n_params_`, `fittedvalues_`,
        `rsquared_`, `aic_` and `summary_`.

        Parameters
        ----------
        X : pd.DataFrame
            Input data, passed to `feature_fn` to build the design matrix.
        y : array-like of shape (n_samples,)
            Target values.

        Returns
        -------
        OLSModel
            The fitted estimator (`self`).

        Raises
        ------
        ValueError
            If `feature_fn(X)` and `y` have different numbers of samples.
        """
        feature = self.feature_fn(X)
        design = feature.to_numpy(dtype=float)
        feature_names = feature.columns

        y = check_array(y, ensure_2d=False, dtype=float)
        if y.shape[0] != design.shape[0]:
            raise ValueError(
                f"X and y have inconsistent numbers of samples: {design.shape[0]} vs {y.shape[0]}"
            )

        self.n_features_in_ = design.shape[1]
        self.model_ = LinearRegression(fit_intercept=self.fit_intercept)
        self.model_.fit(design, y)

        fitted = self.model_.predict(design)
        n = design.shape[0]
        self.n_params_ = self.n_features_in_ + (1 if self.fit_intercept else 0)
        rss = np.sum((y - fitted) ** 2)
        llf = -n / 2 * (np.log(2 * np.pi) + np.log(rss / n) + 1)

        self.fittedvalues_ = fitted
        self.rsquared_ = r2_score(y, fitted)
        self.aic_ = -2 * llf + 2 * self.n_params_

        design_full = (
            np.column_stack([np.ones(n), design]) if self.fit_intercept else design
        )
        coefs = (
            np.concatenate([[self.intercept_], self.model_.coef_])
            if self.fit_intercept
            else self.model_.coef_
        )
        names = (["Intercept"] if self.fit_intercept else []) + list(feature_names)

        dof = n - self.n_params_
        sigma2 = rss / dof
        cov = sigma2 * np.linalg.inv(design_full.T @ design_full)
        std_err = np.sqrt(np.diag(cov))
        t_values = coefs / std_err
        p_values = 2 * stats.t.sf(np.abs(t_values), df=dof)

        self.summary_ = pd.DataFrame(
            {"coef": coefs, "std_err": std_err, "t": t_values, "p_value": p_values},
            index=names,
        )
        return self

    def predict(self, X) -> np.ndarray:
        """Predict targets for `X` with the fitted model.

        Parameters
        ----------
        X : pd.DataFrame
            Input data, passed to `feature_fn` to build the design matrix.

        Returns
        -------
        np.ndarray
            Predicted values, shape (n_samples,).
        """
        check_is_fitted(self, "model_")
        return self.model_.predict(self.feature_fn(X).to_numpy(dtype=float))

    @property
    def coef_(self) -> np.ndarray:
        """np.ndarray: Coefficients of the fitted `LinearRegression` (excluding intercept)."""
        check_is_fitted(self, "model_")
        return self.model_.coef_

    @property
    def intercept_(self) -> float:
        """float: Intercept of the fitted `LinearRegression`."""
        check_is_fitted(self, "model_")
        return float(self.model_.intercept_)


class MixedEffectsModel(BaseEstimator, RegressorMixin):
    """Linear mixed-effects regression on `feature_fn(X)`, with a random
    intercept (and optionally random slope) per group.

    The mixed-effects analog of `OLSModel`: instead of giving every group
    (e.g. sector) its own independently-estimated fixed intercept/slope --
    which needs enough per-group data to avoid the singular/unstable fits
    this project's `OLSModel`-based sector dummies+interactions run into for
    small sectors (see `MIN_POINTS_ABOVE_K` in the notebook) -- a random
    intercept is estimated per group with partial pooling: small groups
    shrink toward the population-level fixed effect instead of blowing up or
    needing a manual "autre" bucket. That's exactly why this should be used
    with the full, ungrouped `sector` rather than the rare-sector-folded one.

    Uses `statsmodels.MixedLM` -- sklearn has no mixed-effects estimator.

    Parameters
    ----------
    feature_fn : Callable[[X], np.ndarray]
        Builds the FIXED-effects design matrix, same convention as
        `OLSModel`. Unlike this project's other `feature_fn`s, it should NOT
        include the group variable's fixed dummies/interactions -- that's
        exactly what `group_col` replaces with a random effect.
    group_col : str
        Column of `X` (a DataFrame) giving each row's group (e.g. "sector").
    random_slope : bool, default False
        If True, also fits a random slope -- on `feature_fn(X)`'s last
        column -- per group, in addition to the random intercept.
    fit_intercept : bool, default True
    feature_names : list[str], optional
        Row labels for `summary_`'s fixed-effects rows.

    Attributes (set by `fit`)
    -------------------------
    coef_, intercept_ : the fixed-effects params (population-level).
    random_effects_ : dict mapping each group seen during `fit` to its
        fitted random effect(s).
    fittedvalues_, rsquared_ : conditional (fixed + random effects) in-sample
        fit -- typically much higher than a marginal (fixed-effects-only) R2,
        since each group's own random effect is fit to that group's own data.
    aic_ : from the ML fit, not REML -- REML likelihood isn't comparable
        across different fixed-effects specifications (only across
        random-effects ones), so it wouldn't be AIC-comparable against this
        project's other models the way ML is.
    summary_ : DataFrame of the FIXED effects only (coef / std_err / t /
        p_value) -- same shape as `OLSModel.summary_` so it drops into the
        same printing loop; per-group random effects are in `random_effects_`.

    Notes
    -----
    `predict` adds each row's group's fitted random effect(s) when that group
    was seen during `fit`, and falls back to the fixed-effects-only
    (population-average) prediction for an unseen group -- there's no data to
    estimate a random effect for a group `fit` never saw.
    """

    # Fitted attributes (trailing underscore) are set in `fit`, following the
    # scikit-learn convention: `__init__` only stores hyperparameters, and
    # `check_is_fitted(self, "model_")` relies on `model_` not existing before `fit`.
    # pylint: disable=attribute-defined-outside-init

    def __init__(
        self,
        feature_fn: Callable,
        group_col: str,
        random_slope: bool = False,
        fit_intercept: bool = True,
        feature_names: list | None = None,
    ):
        self.feature_fn = feature_fn
        self.group_col = group_col
        self.random_slope = random_slope
        self.fit_intercept = fit_intercept
        self.feature_names = feature_names

    def _design(self, raw_design: np.ndarray) -> np.ndarray:
        if self.fit_intercept:
            return np.column_stack([np.ones(len(raw_design)), raw_design])
        return raw_design

    def fit(self, X, y) -> "MixedEffectsModel":
        """Fit the mixed-effects model by maximum likelihood (not REML).

        Sets `model_`, `results_`, `summary_`, `random_effects_`,
        `fittedvalues_`, `rsquared_`, `aic_` and `n_params_`.

        Parameters
        ----------
        X : pd.DataFrame
            Input data: passed to `feature_fn` for the fixed-effects design,
            and must contain `group_col`.
        y : array-like of shape (n_samples,)
            Target values.

        Returns
        -------
        MixedEffectsModel
            The fitted estimator (`self`).

        Raises
        ------
        TypeError
            If `X` is not a DataFrame.
        ValueError
            If the design matrix and `y` have different numbers of samples.
        """
        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                "MixedEffectsModel requires X to be a DataFrame (for group_col)"
            )

        raw_design = self.feature_fn(X)
        design = self._design(raw_design)
        y = check_array(y, ensure_2d=False, dtype=float)
        if y.shape[0] != design.shape[0]:
            raise ValueError(
                f"X and y have inconsistent numbers of samples: {design.shape[0]} vs {y.shape[0]}"
            )
        groups = X[self.group_col].to_numpy()

        exog_re = None
        if self.random_slope:
            exog_re = np.column_stack([np.ones(len(design)), design[:, -1]])

        self.model_ = MixedLM(y, design, groups=groups, exog_re=exog_re)
        self.results_ = self.model_.fit(reml=False)

        feature_names = (
            self.feature_names
            if self.feature_names is not None
            else list(range(raw_design.shape[1]))
        )
        names = (["Intercept"] if self.fit_intercept else []) + list(feature_names)

        fe_params = np.asarray(self.results_.fe_params)
        std_err = np.asarray(self.results_.bse_fe)
        p_values = np.asarray(self.results_.pvalues)[: len(fe_params)]

        self.summary_ = pd.DataFrame(
            {
                "coef": fe_params,
                "std_err": std_err,
                "t": fe_params / std_err,
                "p_value": p_values,
            },
            index=names,
        )

        self.random_effects_ = {
            group: np.asarray(effects)
            for group, effects in self.results_.random_effects.items()
        }
        self.fittedvalues_ = np.asarray(self.results_.fittedvalues)
        self.rsquared_ = r2_score(y, self.fittedvalues_)
        self.aic_ = self.results_.aic
        # invert AIC = -2*llf + 2*k rather than guess statsmodels' internal param-count attribute
        self.n_params_ = round((self.aic_ + 2 * self.results_.llf) / 2)
        return self

    def predict(self, X) -> np.ndarray:
        """Predict targets, adding each row's group random effect(s) when known.

        Rows whose group was not seen during `fit`, or every row when `X` has
        no `group_col` column, get the fixed-effects-only prediction.

        Parameters
        ----------
        X : pd.DataFrame or array-like
            Input data, passed to `feature_fn`. Group random effects are only
            added when `X` is a DataFrame containing `group_col`.

        Returns
        -------
        np.ndarray
            Predicted values, shape (n_samples,).
        """
        check_is_fitted(self, "model_")
        design = self._design(self.feature_fn(X))
        prediction = design @ np.asarray(self.results_.fe_params)

        has_group_col = isinstance(X, pd.DataFrame) and self.group_col in X.columns
        if not has_group_col:
            # no group info (e.g. a synthetic prediction grid) -> population-average,
            # same convention as this project's sector_dummies for a missing column
            return prediction

        for i, group in enumerate(X[self.group_col].to_numpy()):
            effects = self.random_effects_.get(group)
            if effects is None:
                continue  # unseen group -> fixed-effects-only prediction
            prediction[i] += effects[0]
            if self.random_slope and len(effects) > 1:
                prediction[i] += effects[1] * design[i, -1]
        return prediction

    @property
    def coef_(self) -> np.ndarray:
        """np.ndarray: Fixed-effects coefficients, excluding the intercept."""
        check_is_fitted(self, "model_")
        fe_params = np.asarray(self.results_.fe_params)
        return fe_params[1:] if self.fit_intercept else fe_params

    @property
    def intercept_(self) -> float:
        """float: Fixed-effects intercept, or 0.0 when `fit_intercept` is False."""
        check_is_fitted(self, "model_")
        if not self.fit_intercept:
            return 0.0
        return float(np.asarray(self.results_.fe_params)[0])


def poly_basis(degree: int, min_degree: int = 2) -> Callable[[np.ndarray], np.ndarray]:
    """Truncated power basis phi(t) = [t**min_degree, ..., t**degree].

    Used as the `phi` of `PiecewiseModel`: `t` is always `(x - k)_+`, so every
    column is 0 at t=0. `min_degree` must be >= 1 for that to hold (a t**0
    column would add a jump at the knot instead of a smooth correction).
    `min_degree >= 2` (the default) additionally keeps the derivative
    continuous at the knot, since d/dt[t**m] = m * t**(m - 1) is also 0 at
    t=0 for m >= 2.

    Parameters
    ----------
    degree : int
        Highest power in the basis.
    min_degree : int, default 2
        Lowest power in the basis; must be >= 1.

    Returns
    -------
    Callable[[np.ndarray], np.ndarray]
        Function mapping `t` to the (n_samples, degree - min_degree + 1)
        matrix of its powers.

    Raises
    ------
    ValueError
        If `min_degree < 1` or `degree < min_degree`.
    """
    if min_degree < 1:
        raise ValueError(
            "min_degree must be >= 1, otherwise phi(0) != 0 and the fit is discontinuous at k"
        )
    if degree < min_degree:
        raise ValueError(f"degree ({degree}) must be >= min_degree ({min_degree})")

    powers = np.arange(min_degree, degree + 1)

    def phi(t: np.ndarray) -> np.ndarray:
        """Evaluate the truncated power basis.

        Parameters
        ----------
        t : np.ndarray
            Values to evaluate, flattened to a column.

        Returns
        -------
        np.ndarray
            `t` raised to each power from `min_degree` to `degree`, shape
            (n_samples, degree - min_degree + 1).
        """
        return np.asarray(t, dtype=float).reshape(-1, 1) ** powers

    return phi


def power_basis(t: np.ndarray) -> np.ndarray:
    """Power-regression basis phi(t) = [log(1 - t)] -- the same log(1 - x) transform
    this project's `reg_power`/`power_numeric_features` use, applied to `t = (x - k)_+`
    instead of `x` directly, for `PiecewiseModel`'s "after k" piece.

    phi(0) = log(1) = 0, so continuity in VALUE at the knot still holds (see
    `PiecewiseModel`'s docstring). Unlike `poly_basis`, this does NOT give C1
    continuity: phi'(t) = -1 / (1 - t), which is -1 (not 0) at t=0, so the slope
    is free to kink at k.

    Parameters
    ----------
    t : np.ndarray
        Values to evaluate (expected < 1), flattened to a column.

    Returns
    -------
    np.ndarray
        `log(1 - t)`, shape (n_samples, 1).
    """
    return np.log(1 - np.asarray(t, dtype=float)).reshape(-1, 1)


class PiecewiseModel(BaseEstimator, RegressorMixin):
    """A single linear model on a truncated-power design, continuous at the knot `k`.

    Formula
    -------
    y = b0 + b1 * x + phi((x - k)_+) . gamma [+ extra covariates]

    where `(x - k)_+ = max(0, x - k)` and `phi` maps that (always >= 0, and
    exactly 0 for x <= k) scalar to the "after k" model's own feature
    columns — e.g. `poly_basis(n)` gives `phi(t) = [t**2, ..., t**n]` for a
    degree-n polynomial "after k" model.

    Continuity at the knot is a structural consequence of this construction,
    not a constraint solved after fitting two separate models: every column
    of `phi((x - k)_+)` evaluates to `phi(0)` at x=k, so if `phi(0) == 0`
    (elementwise) the "after k" block contributes nothing exactly at the
    knot and the fitted curve reduces to `b0 + b1 * k` from both sides —
    this is C0 continuity, guaranteed for ANY `phi` with `phi(0) == 0`.

    C1 continuity (matching derivative too) additionally requires
    `phi'(0) == 0`, which holds for `poly_basis` (pure integer powers >= 2)
    but not in general — e.g. a `phi` with a bare linear term `t**1` gives a
    classic linear-spline "hinge": continuous value, but the slope is free
    to kink at k.

    Only one `LinearRegression` is fit, on the concatenated design — there
    is no separate "before k" / "after k" model glued together afterwards.

    Parameters
    ----------
    k : float
        The breakpoint. A plain hyperparameter — tune it with
        `GridSearchCV`/`RandomizedSearchCV` like any other.
    phi : Callable[[np.ndarray], np.ndarray]
        Maps the 1D array of `(x - k)_+` values to the "after k" model's
        feature matrix, shape (n_samples, n_extra_features). See
        `poly_basis` for the polynomial case.
    x_col : str, default "x"
        Column name to read the breakpoint variable from when `X` is a
        DataFrame (required whenever `extra_features` is set — a plain
        array has nowhere to carry extra covariates). Ignored when `X` is
        array-like: `X` is then used directly as the breakpoint variable
        and this whole DataFrame path is skipped.
    extra_features : Callable[[pd.DataFrame], np.ndarray], optional
        Maps the full input DataFrame to extra covariate columns (e.g. a
        `sector` one-hot encoding) that don't depend on `k`. Requires `X`
        to be a DataFrame in `fit`/`predict`.
    combine_extra : Callable[[np.ndarray, np.ndarray], np.ndarray], optional
        Combines the truncated-power numeric block `[x, phi((x-k)_+)]` with
        `extra_features(X)`. Defaults to a plain `hstack` (extra columns as
        independent additive terms). Pass e.g. a `(numeric, dummies) ->
        [numeric, dummies, numeric*dummies]` interaction-builder to let
        `extra_features`' categories have their own slope on `x`, not just
        their own intercept shift. Ignored if `extra_features` is None.
    fit_intercept : bool, default True

    Notes
    -----
    `x` itself stays a single feature — `extra_features`/`combine_extra` are
    the extension point for everything else (categorical covariates,
    interactions, ...) rather than generalizing `k`/`phi` to several `x`.
    """

    # Fitted attributes (trailing underscore) are set in `fit`, following the
    # scikit-learn convention: `__init__` only stores hyperparameters, and
    # `check_is_fitted(self, "model_")` relies on `model_` not existing before `fit`.
    # pylint: disable=attribute-defined-outside-init

    def __init__(
        self,
        k: float,
        phi: Callable[[np.ndarray], np.ndarray],
        x_col: str = "x",
        extra_features: Callable[[pd.DataFrame], np.ndarray] | None = None,
        combine_extra: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
        fit_intercept: bool = True,
    ):
        self.k = k
        self.phi = phi
        self.x_col = x_col
        self.extra_features = extra_features
        self.combine_extra = combine_extra
        self.fit_intercept = fit_intercept

    def _extract_x(self, X) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            if self.x_col not in X.columns:
                raise ValueError(f"X is missing the '{self.x_col}' column")
            return X[self.x_col].to_numpy(dtype=float)

        x = check_array(X, ensure_2d=False, dtype=float)
        if x.ndim == 2:
            if x.shape[1] != 1:
                raise ValueError(
                    f"PiecewiseModel only supports a single breakpoint feature, got {x.shape[1]}"
                )
            return x[:, 0]
        if x.ndim != 1:
            raise ValueError(f"Expected a 1D array of x values, got shape {x.shape}")
        return x

    def _design_matrix(self, X) -> np.ndarray:
        x = self._extract_x(X)
        after_k = np.maximum(x - self.k, 0.0)
        numeric = np.hstack([x.reshape(-1, 1), self.phi(after_k)])

        if self.extra_features is None:
            return numeric

        if not isinstance(X, pd.DataFrame):
            raise TypeError("extra_features requires X to be a DataFrame")
        extra = self.extra_features(X)

        if self.combine_extra is not None:
            return self.combine_extra(numeric, extra)
        return np.hstack([numeric, extra])

    def fit(self, X, y) -> "PiecewiseModel":
        """Fit a single `LinearRegression` on the truncated-power design.

        Sets `model_` and `n_features_in_`.

        Parameters
        ----------
        X : pd.DataFrame or array-like
            Breakpoint variable, either as the `x_col` column of a DataFrame
            or directly as a 1D / single-column array.
        y : array-like of shape (n_samples,)
            Target values.

        Returns
        -------
        PiecewiseModel
            The fitted estimator (`self`).

        Raises
        ------
        ValueError
            If the design matrix and `y` have different numbers of samples.
        """
        design = self._design_matrix(X)
        y = check_array(y, ensure_2d=False, dtype=float)
        if y.shape[0] != design.shape[0]:
            raise ValueError(
                f"X and y have inconsistent numbers of samples: {design.shape[0]} vs {y.shape[0]}"
            )

        self.n_features_in_ = design.shape[1]
        self.model_ = LinearRegression(fit_intercept=self.fit_intercept)
        self.model_.fit(design, y)
        return self

    def predict(self, X) -> np.ndarray:
        """Predict targets for `X` with the fitted model.

        Parameters
        ----------
        X : pd.DataFrame or array-like
            Same format as in `fit`.

        Returns
        -------
        np.ndarray
            Predicted values, shape (n_samples,).
        """
        check_is_fitted(self, "model_")
        return self.model_.predict(self._design_matrix(X))

    @property
    def coef_(self) -> np.ndarray:
        """np.ndarray: Coefficients of the fitted `LinearRegression` (excluding intercept)."""
        check_is_fitted(self, "model_")
        return self.model_.coef_

    @property
    def intercept_(self) -> float:
        """float: Intercept of the fitted `LinearRegression`."""
        check_is_fitted(self, "model_")
        return float(self.model_.intercept_)
