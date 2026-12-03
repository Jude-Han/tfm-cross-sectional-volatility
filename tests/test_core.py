import numpy as np
import pandas as pd
import pytest

from tfm_xs_vol.baselines import har_forecast, market_forecast
from tfm_xs_vol.contexts import MODES, ContextSpec, build_context
from tfm_xs_vol.features import (ASSET_FEATURES, default_feature_sets, demean_by_date,
                                 make_features, make_targets)
from tfm_xs_vol.metrics import dm_test, qlike
from tfm_xs_vol.synthetic import make_panel
from tfm_xs_vol.tfm import OLSQuantiles, expected_exp, midpoint_levels, predict_quantiles


@pytest.fixture(scope="module")
def panel():
    df, vix = make_panel(n_assets=8, n_days=500, seed=1, jump_days=(400,))
    out = {}
    for h in (1, 5):
        d = make_targets(make_features(df, vix), h)
        out[h] = demean_by_date(d, ASSET_FEATURES + ["log_rs_neg"])
    return out


def test_target_is_forward_mean(panel):
    d = panel[5]
    a = d.loc[d["asset"] == "S00"].reset_index(drop=True)
    t = 100
    expected = a.loc[t + 1:t + 5, "rv"].mean()
    assert np.isclose(a.loc[t, "rv_fwd_5"], expected)
    assert np.isnan(a["rv_fwd_5"].iloc[-1])  # last rows have no future


def test_decomposition_is_exact(panel):
    d = panel[5].dropna(subset=["y_5"])
    assert np.allclose(d["M_5"] + d["U_5"], d["y_5"])
    assert np.allclose(d.groupby("tidx")["U_5"].mean(), 0, atol=1e-10)


@pytest.mark.parametrize("h", [1, 5])
@pytest.mark.parametrize("mode", MODES)
def test_no_leakage(panel, h, mode):
    d = panel[h]
    fs = default_feature_sets(d)
    for t in (300, 401, 450):
        asset = "S03" if mode == "ts" else None
        ctx = build_context(d, t, ContextSpec(mode, h, W=200, L=60), fs[mode], asset=asset)
        assert len(ctx.y_ctx) > 0
        assert (ctx.ctx_rows["tidx"] + h <= t).all()
        assert (ctx.q_rows["tidx"] == t).all()
        if mode == "xs":
            assert (ctx.ctx_rows["tidx"] == t - h).all()


def test_qlike():
    assert np.allclose(qlike([1.0, 2.0], [1.0, 2.0]), 0)
    assert (qlike([1.0], [2.0]) > 0).all() and (qlike([2.0], [1.0]) > 0).all()


def test_dm_sign():
    rng = np.random.default_rng(0)
    a = rng.normal(1.0, 0.1, 400)
    b = a + 0.05 + rng.normal(0, 0.01, 400)
    r = dm_test(a, b, h=1)
    assert r["stat"] < 0 and r["pvalue"] < 0.01


def test_expected_exp_lognormal():
    # Y ~ N(0, 0.5^2): E[exp Y] = exp(0.125)
    lv = midpoint_levels(199)
    from scipy.stats import norm
    Q = (0.5 * norm.ppf(lv))[None, :]
    assert abs(expected_exp(Q)[0] - np.exp(0.125)) < 0.01


def test_baselines_and_ols_adapter(panel):
    d = panel[1]
    t = 450
    har = har_forecast(d, t, 1, window=300)
    assert len(har) == 8 and (har["forecast"] > 0).all()
    M, s2 = market_forecast(d, t, 1, window=300)
    assert np.isfinite(M) and s2 > 0
    fs = default_feature_sets(d)
    ctx = build_context(d, t, ContextSpec("panel", 1, L=60), fs["panel"])
    Q = predict_quantiles(OLSQuantiles(), ctx.X_ctx, ctx.y_ctx, ctx.X_q, midpoint_levels(21))
    assert Q.shape == (len(ctx.X_q), 21) and np.all(np.diff(Q, axis=1) >= 0)
