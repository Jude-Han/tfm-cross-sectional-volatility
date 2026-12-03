"""Forecast evaluation: QLIKE, loss ratios, Diebold-Mariano with HAC variance."""
from __future__ import annotations

import numpy as np
from scipy import stats


def qlike(rv, f):
    """QLIKE(RV, F) = RV/F - log(RV/F) - 1  (>= 0, = 0 iff F = RV). Robust to a noisy RV proxy."""
    r = np.asarray(rv, dtype=float) / np.asarray(f, dtype=float)
    return r - np.log(r) - 1.0


def mse_log(rv, f):
    return (np.log(np.asarray(rv, dtype=float)) - np.log(np.asarray(f, dtype=float))) ** 2


def newey_west_var(d: np.ndarray, lags: int) -> float:
    """HAC long-run variance of the mean of d with a Bartlett kernel."""
    d = np.asarray(d, dtype=float) - np.mean(d)
    n = len(d)
    v = d @ d / n
    for k in range(1, lags + 1):
        w = 1.0 - k / (lags + 1)
        v += 2 * w * (d[k:] @ d[:-k]) / n
    return v


def dm_test(loss_a, loss_b, h: int = 1) -> dict:
    """Diebold-Mariano test of equal expected loss, d = loss_a - loss_b.

    HAC with h-1 lags (overlapping h-step targets) and the Harvey-Leybourne-Newbold
    small-sample correction; t distribution with n-1 dof.
    Negative statistic => model a has lower loss.
    """
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 3:
        return {"stat": np.nan, "pvalue": np.nan, "n": n}
    var = newey_west_var(d, max(h - 1, 0)) / n
    stat = np.mean(d) / np.sqrt(var)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat *= hln
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return {"stat": float(stat), "pvalue": float(p), "n": n}
