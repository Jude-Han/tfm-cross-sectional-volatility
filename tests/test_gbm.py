import numpy as np
import pandas as pd
import pytest

from tfm_xs_vol.gbm import training_rows


def test_training_rows_no_lookahead():
    df = pd.DataFrame({"tidx": np.repeat(np.arange(100), 3), "x": 1.0, "y_5": 0.0})
    r, h = 60, 5
    tr = training_rows(df, r, h, ["x"], "y_5")
    assert (tr["tidx"] + h <= r).all() and tr["tidx"].max() == r - h
    tr_w = training_rows(df, r, h, ["x"], "y_5", window=20)
    assert tr_w["tidx"].nunique() == 20


def test_fit_lgbm_recovers_signal():
    pytest.importorskip("lightgbm")
    from tfm_xs_vol.gbm import fit_lgbm
    rng = np.random.default_rng(0)
    n = 4000
    X = rng.normal(size=(n, 2))
    y = 0.8 * X[:, 0] + 0.1 * rng.normal(size=n)
    m, s2 = fit_lgbm(X, y, np.arange(n))
    assert 0.003 < s2 < 0.05
    assert np.corrcoef(m.predict(X), y)[0, 1] > 0.95


def test_quantile_gbm_monotone_and_calibrated():
    pytest.importorskip("lightgbm")
    from tfm_xs_vol.gbm import fit_lgbm_quantiles
    from tfm_xs_vol.tfm import midpoint_levels
    rng = np.random.default_rng(1)
    n = 6000
    X = rng.normal(size=(n, 2))
    y = X[:, 0] + 0.3 * rng.standard_t(5, size=n)
    Q = fit_lgbm_quantiles(X, y, np.arange(n)).predict(X[:2000], midpoint_levels(49))
    assert Q.shape == (2000, 49) and (np.diff(Q, axis=1) >= 0).all()
    pit = (Q < y[:2000, None]).mean(axis=1)
    assert 0.74 < ((pit > 0.1) & (pit < 0.9)).mean() < 0.9
