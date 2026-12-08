"""Econometric baselines.

Log-HAR (Corsi 2009 in logs):  y^{(h)}_{i,t} = b0 + b_d log RV_d + b_w log RV_w + b_m log RV_m + e
Variance forecast via log-normal retransformation: exp(y_hat + s^2/2).

`har_forecast` re-estimates at every origin on a rolling window (default 630 days,
as in Audrino & Chassot, "HARd to Beat"), per asset or pooled.
`market_forecast` is the time-series model for M^{(h)}_t used by the `decomp` layout.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .contexts import ContextSpec, build_context
from .features import ASSET_FEATURES, MARKET_FEATURES


def ols_fit_predict(X: np.ndarray, y: np.ndarray, Xq: np.ndarray) -> tuple[np.ndarray, float]:
    """OLS with intercept. Returns (predictions, residual variance)."""
    A = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ beta
    dof = max(len(y) - A.shape[1], 1)
    s2 = float(resid @ resid / dof)
    return np.column_stack([np.ones(len(Xq)), Xq]) @ beta, s2


def har_forecast(df: pd.DataFrame, t: int, h: int, window: int = 630, pooled: bool = False,
                 extra_features: list[str] | None = None) -> pd.DataFrame:
    """Variance forecasts for all assets at origin t. Columns: asset, tidx, forecast."""
    feats = ASSET_FEATURES + (extra_features or [])
    rows = []
    if pooled:
        ctx = build_context(df, t, ContextSpec("panel", h, L=window), feats)
        if len(ctx.y_ctx) > len(feats) + 1 and len(ctx.X_q):
            yhat, s2 = ols_fit_predict(ctx.X_ctx, ctx.y_ctx, ctx.X_q)
            out = ctx.q_rows.assign(forecast=np.exp(yhat + s2 / 2))
            return out[["asset", "tidx", "forecast"]]
        return pd.DataFrame(columns=["asset", "tidx", "forecast"])
    for a in df.loc[df["tidx"] == t, "asset"].unique():
        ctx = build_context(df, t, ContextSpec("ts", h, W=window), feats, asset=a)
        if len(ctx.y_ctx) <= len(feats) + 1 or not len(ctx.X_q):
            continue
        yhat, s2 = ols_fit_predict(ctx.X_ctx, ctx.y_ctx, ctx.X_q)
        rows.append({"asset": a, "tidx": t, "forecast": float(np.exp(yhat[0] + s2 / 2))})
    return pd.DataFrame(rows, columns=["asset", "tidx", "forecast"])


MARKET_MODELS = ("har", "har-vix")


def market_forecast(df: pd.DataFrame, t: int, h: int, window: int = 630,
                    model: str = "har") -> tuple[float, float]:
    """Time-series model for the market part M^{(h)}_t of the decomp layout.

    model="har"     : M on (m_d, m_w, m_m)                      -- market HAR
    model="har-vix" : M on (m_d, m_w, m_m, log VIX^2_t)         -- market HAR-VIX
    VIX is the option market's 30-day forward-looking variance, so it reacts to a
    regime change the same day, while the HAR lags only see realized history.

    Returns (M_hat, residual variance); NaN if the model cannot be fit (e.g. no VIX).
    Swap this for Chronos-2 etc. -- the decomp layout only needs a mean and a variance.
    """
    from .features import VIX_FEATURE
    if model not in MARKET_MODELS:
        raise ValueError(f"market model must be one of {MARKET_MODELS}")
    feats = list(MARKET_FEATURES)
    if model == "har-vix":
        if VIX_FEATURE not in df:
            return np.nan, np.nan
        feats.append(VIX_FEATURE)
    ycol = f"M_{h}"
    dates = df.groupby("tidx")[feats + [ycol]].first()
    hist = dates.loc[(dates.index + h <= t) & (dates.index > t - h - window)].dropna()
    if t not in dates.index or len(hist) <= len(feats) + 1:
        return np.nan, np.nan
    xq = dates.loc[[t], feats].to_numpy(dtype=float)
    if not np.isfinite(xq).all():
        return np.nan, np.nan
    yhat, s2 = ols_fit_predict(hist[feats].to_numpy(dtype=float), hist[ycol].to_numpy(dtype=float), xq)
    return float(yhat[0]), s2
