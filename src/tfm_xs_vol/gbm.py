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


def training_rows(df: pd.DataFrame, r: int, h: int, features: list[str], target: str,
                  window: int | None = None) -> pd.DataFrame:
    """Rows whose target is observed by refit date r (tidx + h <= r): no look-ahead."""
    rows = df.loc[df["tidx"] + h <= r]
    if window:
        rows = rows.loc[rows["tidx"] > r - h - window]
    return rows.dropna(subset=features + [target])
