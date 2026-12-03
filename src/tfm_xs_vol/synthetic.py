"""Synthetic panel with a common volatility factor, for tests and dry runs.

log var_{i,t} = a_i + b_i * f_t + e_{i,t}
f_t  : persistent AR(1) market factor with occasional level jumps (crisis regimes)
e    : idiosyncratic AR(1)
RV   = var * chi2_k / k  (measurement noise); rs_neg = share * RV
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_panel(n_assets: int = 20, n_days: int = 900, seed: int = 0, jump_days=(750,)) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    f = np.zeros(n_days)
    for t in range(1, n_days):
        f[t] = 0.97 * f[t - 1] + 0.15 * rng.standard_normal()
        if t in jump_days:
            f[t] += 1.5
    a = rng.normal(-9.0, 0.5, n_assets)
    b = rng.uniform(0.7, 1.3, n_assets)
    e = np.zeros((n_days, n_assets))
    for t in range(1, n_days):
        e[t] = 0.8 * e[t - 1] + 0.25 * rng.standard_normal(n_assets)
    logvar = a[None, :] + b[None, :] * f[:, None] + e
    rv = np.exp(logvar) * rng.chisquare(20, size=logvar.shape) / 20
    dates = pd.bdate_range("2015-01-02", periods=n_days)
    df = pd.DataFrame({
        "date": np.repeat(dates, n_assets),
        "asset": np.tile([f"S{i:02d}" for i in range(n_assets)], n_days),
        "rv": rv.ravel(),
    })
    df["rs_neg"] = df["rv"] * rng.uniform(0.4, 0.6, len(df))
    size = np.tile(rng.lognormal(0, 1, n_assets), n_days)
    df["quote_volume"] = size * rng.lognormal(0, 0.3, len(df))
    vix = pd.Series(100 * np.sqrt(252 * np.exp(-9.0 + f + 0.3)), index=dates, name="VIXCLS")
    return df, vix
