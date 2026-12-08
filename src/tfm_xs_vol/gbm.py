"""Pooled LightGBM baseline for H4 (fixed or periodically refit training window).

Unlike the TFMs and OLS, which are re-fit on a fresh context at every origin, LightGBM is
trained on a long pooled history and then *kept* until the next refit:

    fixed   : trained once, on all rows usable at the first origin, never refit
    monthly : refit every `refit_every` trading days (default 22) on an expanding window

The log forecast mu and a residual variance s2 (from a time-ordered validation split) give the
level forecast exp(mu + s2/2), the same Gaussian correction the OLS baseline uses.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_PARAMS = dict(
    objective="regression", learning_rate=0.03, num_leaves=15, min_child_samples=100,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
    n_estimators=2000, verbose=-1,
)


def fit_lgbm(X: np.ndarray, y: np.ndarray, order: np.ndarray, params: dict | None = None,
             val_frac: float = 0.1, seed: int = 0):
    """Fit with early stopping on the last `val_frac` of dates, then refit on all rows.

    `order` is the date index (tidx) of each row; the validation block is the latest dates,
    so the number of trees and s2 are chosen out of sample in time.
    Returns (model, s2) with s2 the validation residual variance.
    """
    import lightgbm as lgb

    p = {**DEFAULT_PARAMS, **(params or {}), "random_state": seed}
    cut = np.quantile(order, 1 - val_frac)
    tr, va = order < cut, order >= cut
    m = lgb.LGBMRegressor(**p)
    m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    best = max(int(m.best_iteration_ or p["n_estimators"]), 50)
    s2 = float(np.var(y[va] - m.predict(X[va], num_iteration=best)))
    final = lgb.LGBMRegressor(**{**p, "n_estimators": best})
    final.fit(X, y)
    return final, s2


QUANTILE_LEVELS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975, 0.99)


class QuantileGBM:
    """One LightGBM quantile regressor per level; predictions are sorted (rearrangement, so the
    quantiles never cross) and linearly interpolated to any levels inside [min, max] level."""

    def __init__(self, models: list, levels):
        self.models, self.levels = models, np.asarray(levels, float)

    def predict(self, X: np.ndarray, out_levels) -> np.ndarray:
        Q = np.sort(np.column_stack([m.predict(X) for m in self.models]), axis=1)
        return np.vstack([np.interp(out_levels, self.levels, row) for row in Q])


def fit_lgbm_quantiles(X: np.ndarray, y: np.ndarray, order: np.ndarray, levels=QUANTILE_LEVELS,
                       params: dict | None = None, val_frac: float = 0.1, seed: int = 0) -> QuantileGBM:
    """Distribution baseline: LightGBM quantile regression at `levels`.

    The number of trees is chosen once, by early stopping of the median (pinball loss) on the
    latest `val_frac` of dates; every level is then fit on all rows with that many trees.
    """
    import lightgbm as lgb

    base = {**DEFAULT_PARAMS, "learning_rate": 0.05, "n_estimators": 1000, **(params or {}),
            "random_state": seed, "objective": "quantile"}
    cut = np.quantile(order, 1 - val_frac)
    tr, va = order < cut, order >= cut
    med = lgb.LGBMRegressor(**{**base, "alpha": 0.5, "metric": "quantile"})
    med.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], callbacks=[lgb.early_stopping(50, verbose=False)])
    best = max(int(med.best_iteration_ or base["n_estimators"]), 50)
    models = []
    for a in levels:
        m = lgb.LGBMRegressor(**{**base, "alpha": a, "n_estimators": best})
        m.fit(X, y)
        models.append(m)
    return QuantileGBM(models, levels)


def training_rows(df: pd.DataFrame, r: int, h: int, features: list[str], target: str,
                  window: int | None = None) -> pd.DataFrame:
    """Rows whose target is observed by refit date r (tidx + h <= r): no look-ahead."""
    rows = df.loc[df["tidx"] + h <= r]
    if window:
        rows = rows.loc[rows["tidx"] > r - h - window]
    return rows.dropna(subset=features + [target])
