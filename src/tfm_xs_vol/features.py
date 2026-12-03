"""HAR features, h-step targets and the market/relative decomposition.

Input is a *long* panel with one row per (date, asset):

    date (datetime64), asset (str), rv (float, daily realized variance, decimal^2)
    optional: rs_neg, rs_pos, bpv, rq

Notation (see docs/experiment_design.md):
    y^{(h)}_{i,t} = log( (1/h) * sum_{k=1..h} RV_{i,t+k} )          target
    M^{(h)}_t     = mean_j y^{(h)}_{j,t}                              market part
    U^{(h)}_{i,t} = y^{(h)}_{i,t} - M^{(h)}_t                         relative part
    m_t           = mean_j log RV_{j,t}                               market feature

The target y^{(h)}_{i,t} only becomes known at the close of trading day t+h.
`tidx` is the position of `date` on the panel's common trading calendar and is what
the leakage rule in contexts.py works with.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ASSET_FEATURES = ["log_rv_d", "log_rv_w", "log_rv_m"]  # always present
OPTIONAL_ASSET_FEATURES = ["log_rs_neg"]               # used when rs_neg is available
MARKET_FEATURES = ["m_d", "m_w", "m_m"]                # date-level, identical across assets
VIX_FEATURE = "log_vix2"


def add_trading_index(df: pd.DataFrame) -> pd.DataFrame:
    """Attach `tidx`, the integer position of each date on the common trading calendar."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    cal = np.sort(out["date"].unique())
    out["tidx"] = np.searchsorted(cal, out["date"].to_numpy())
    return out.sort_values(["asset", "tidx"]).reset_index(drop=True)


def check_contiguous(df: pd.DataFrame) -> pd.Series:
    """Return, per asset, the number of calendar days missing inside its sample.

    Rolling windows below are positional within each asset, so gaps would silently mix
    non-adjacent days. Reindex or drop assets with gaps > 0 before building features.
    """
    def gaps(s: pd.Series) -> int:
        return int(s.max() - s.min() + 1 - s.nunique())
    return df.groupby("asset")["tidx"].apply(gaps)


def make_features(df: pd.DataFrame, vix: pd.Series | None = None) -> pd.DataFrame:
    """Add log-HAR features, market features and (optionally) log VIX^2 on a daily scale."""
    out = add_trading_index(df) if "tidx" not in df else df.sort_values(["asset", "tidx"]).copy()
    if (out["rv"] <= 0).any():
        raise ValueError("rv must be strictly positive (log is taken).")
    g = out.groupby("asset", sort=False)["rv"]
    out["log_rv_d"] = np.log(out["rv"])
    out["log_rv_w"] = np.log(g.transform(lambda s: s.rolling(5).mean()))
    out["log_rv_m"] = np.log(g.transform(lambda s: s.rolling(22).mean()))
    if "rs_neg" in out:
        out["log_rs_neg"] = np.log(out["rs_neg"].clip(lower=1e-12))

    by_date = out.groupby("tidx")
    out["m_d"] = by_date["log_rv_d"].transform("mean")
    out["m_w"] = by_date["log_rv_w"].transform("mean")
    out["m_m"] = by_date["log_rv_m"].transform("mean")

    if vix is not None:
        v = vix.copy()
        v.index = pd.to_datetime(v.index)
        # VIX is annualised % vol over 30 calendar days -> daily variance scale
        daily_var = (v / 100.0) ** 2 / 252.0
        out[VIX_FEATURE] = np.log(out["date"].map(daily_var))
    return out


def make_targets(df: pd.DataFrame, h: int) -> pd.DataFrame:
    """Add y_{h}, M_{h}, U_{h} and rv_fwd_{h} (the realized average variance being forecast)."""
    if h < 1:
        raise ValueError("h must be >= 1")
    out = df.sort_values(["asset", "tidx"]).copy()
    g = out.groupby("asset", sort=False)["rv"]
    # mean of rv over t+1..t+h, aligned at t
    fwd = g.transform(lambda s: s.shift(-1).rolling(h).mean().shift(-(h - 1)))
    out[f"rv_fwd_{h}"] = fwd
    out[f"y_{h}"] = np.log(fwd)
    out[f"M_{h}"] = out.groupby("tidx")[f"y_{h}"].transform("mean")
    out[f"U_{h}"] = out[f"y_{h}"] - out[f"M_{h}"]
    return out


def demean_by_date(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Cross-sectionally demeaned copies of `cols`, named `<col>_dm`."""
    out = df.copy()
    for c in cols:
        out[f"{c}_dm"] = out[c] - out.groupby("tidx")[c].transform("mean")
    return out


def default_feature_sets(df: pd.DataFrame) -> dict[str, list[str]]:
    """Feature lists per layout, depending on which columns exist."""
    asset = ASSET_FEATURES + [c for c in OPTIONAL_ASSET_FEATURES if c in df]
    common = MARKET_FEATURES + ([VIX_FEATURE] if VIX_FEATURE in df else [])
    return {
        "ts": asset + ([VIX_FEATURE] if VIX_FEATURE in df else []),
        "xs": asset,                      # market/VIX are constant within one date -> useless
        "panel": asset + common,
        "decomp": [f"{c}_dm" for c in asset],  # relative features only; level goes to the market model
        "har": ASSET_FEATURES,
        "market_har": MARKET_FEATURES,
    }
