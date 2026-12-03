"""Adapters that turn a regressor into predictive quantiles of the log target.

Supported names:
    "tabpfn" : tabpfn.TabPFNRegressor   predict(X, output_type="quantiles", quantiles=[...])
    "tabicl" : tabicl.TabICLRegressor   predict(X, output_type="quantiles", alphas=[...])
    "ols"    : Gaussian OLS stand-in, no extra dependency (smoke tests / dry runs)

Licences: TabPFN-2.5 and later weights are non-commercial (research use is fine);
TabICLv2 is permissive. See README.

From quantiles of Y = log RV we compute E[exp(Y)] directly (no log-normal assumption):
with K equally spaced mid-point levels q_k = (k - 1/2)/K, E[exp(Y)] ~ mean_k exp(Q(q_k)).
Tails beyond the outermost levels are truncated, which biases slightly downward.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from .baselines import ols_fit_predict


def midpoint_levels(K: int = 49) -> np.ndarray:
    return (np.arange(1, K + 1) - 0.5) / K


class OLSQuantiles:
    """Gaussian predictive distribution from OLS; mimics the TFM interface."""

    def fit(self, X, y):
        self.X_, self.y_ = np.asarray(X), np.asarray(y)
        return self

    def predict_quantiles(self, Xq, levels):
        mu, s2 = ols_fit_predict(self.X_, self.y_, np.asarray(Xq))
        return mu[:, None] + np.sqrt(s2) * norm.ppf(levels)[None, :]


def make_model(name: str, **kwargs):
    if name == "tabpfn":
        from tabpfn import TabPFNRegressor
        return TabPFNRegressor(**kwargs)
    if name == "tabicl":
        from tabicl import TabICLRegressor
        return TabICLRegressor(**kwargs)
    if name == "ols":
        return OLSQuantiles()
    raise ValueError(f"unknown model {name!r}")


def predict_quantiles(model, X_ctx, y_ctx, X_q, levels) -> np.ndarray:
    """Fit on the context (= in-context learning for TFMs) and return (n_query, K) quantiles."""
    model.fit(X_ctx, y_ctx)
    if isinstance(model, OLSQuantiles):
        return model.predict_quantiles(X_q, levels)
    cls = type(model).__name__
    if cls == "TabPFNRegressor":
        qs = model.predict(X_q, output_type="quantiles", quantiles=list(levels))
        return np.column_stack(qs)
    if cls == "TabICLRegressor":
        return np.asarray(model.predict(X_q, output_type="quantiles", alphas=list(levels)))
    raise TypeError(f"no quantile adapter for {cls}")


def expected_exp(Q: np.ndarray) -> np.ndarray:
    """E[exp(Y)] from mid-point quantiles, row-wise."""
    return np.exp(Q).mean(axis=1)
