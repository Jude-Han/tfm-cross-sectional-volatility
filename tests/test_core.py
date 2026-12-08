import numpy as np
import pandas as pd
import pytest

from tfm_xs_vol.baselines import har_forecast, market_forecast
from tfm_xs_vol.contexts import MODES, ContextSpec, build_context
from tfm_xs_vol.features import (add_cross_section, default_feature_sets, make_features,
                                 make_targets, universe_mask)
from tfm_xs_vol.metrics import dm_test, qlike
from tfm_xs_vol.synthetic import make_panel
from tfm_xs_vol.tfm import OLSQuantiles, expected_exp, midpoint_levels, predict_quantiles


@pytest.fixture(scope="module")
def panel():
    df, vix = make_panel(n_assets=8, n_days=500, seed=1, jump_days=(400,))
    out = {}
    for h in (1, 5):
        out[h] = add_cross_section(make_targets(make_features(df, vix), h), h)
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


def test_reindex_fills_gaps_with_nan():
    df, _ = make_panel(n_assets=3, n_days=120, seed=2)
    drop = (df["asset"] == "S01") & (df["date"] == df["date"].unique()[60])
    d = make_features(df.loc[~drop])
    s1 = d.loc[d["asset"] == "S01"].reset_index(drop=True)
    assert len(s1) == 120 and np.isnan(s1.loc[60, "rv"])
    # every weekly window touching the gap is NaN, the next clean one is not
    assert s1.loc[60:64, "log_rv_w"].isna().all() and np.isfinite(s1.loc[65, "log_rv_w"])


def test_universe_mask_no_lookahead():
    df, _ = make_panel(n_assets=10, n_days=300, seed=3)
    d = make_targets(make_features(df), 1)
    m1 = universe_mask(d, top=4, lookback=30, min_history=100)
    # changing volume after day 200 must not change membership up to day 200
    d2 = d.copy()
    d2.loc[d2["tidx"] > 200, "quote_volume"] *= np.random.default_rng(0).lognormal(0, 3, (d2["tidx"] > 200).sum())
    m2 = universe_mask(d2, top=4, lookback=30, min_history=100)
    early = d["tidx"] <= 200
    assert (m1[early] == m2[early]).all()
    per_day = d.loc[m1].groupby("tidx").size()
    assert per_day.max() == 4 and d.loc[m1, "tidx"].min() >= 99


def test_market_forecast_vix(panel):
    d = panel[1]
    M0, s0 = market_forecast(d, 450, 1, window=300, model="har")
    M1, s1 = market_forecast(d, 450, 1, window=300, model="har-vix")
    assert np.isfinite(M1) and s1 > 0 and M0 != M1
    # synthetic VIX is driven by the true market factor, so adding it must not hurt the in-sample fit much
    assert s1 <= s0 * 1.05
    no_vix = d.drop(columns=["log_vix2"])
    assert np.isnan(market_forecast(no_vix, 450, 1, window=300, model="har-vix")[0])
