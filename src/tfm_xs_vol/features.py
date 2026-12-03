"""HAR features, h-step targets, liquidity universe and the market/relative decomposition.

Input is a *long* panel with one row per (date, asset):

    date (datetime64), asset (str), rv (float, daily realized variance, decimal^2)
    optional: rs_neg, rs_pos, bpv, rq, quote_volume

Pipeline (see scripts/run_pilot.py::prepare):
    make_features   asset-level HAR features (needs each asset on a gap-free calendar)
    make_targets    asset-level h-step targets
    universe_mask   which (asset, date) rows are in the research universe (no look-ahead)
    add_cross_section  date-level statistics computed over the rows that remain

Notation (docs/experiment_design.md):
    y^{(h)}_{i,t} = log( (1/h) * sum_{k=1..h} RV_{i,t+k} )          target
    M^{(h)}_t     = mean_j y^{(h)}_{j,t}                              market part
    U^{(h)}_{i,t} = y^{(h)}_{i,t} - M^{(h)}_t                         relative part
    m_t           = mean_j log RV_{j,t}                               market feature

y^{(h)}_{i,t} becomes known only at the end of day t+h. `tidx` is the position of `date`
on the panel's common calendar and is what the leakage rule in contexts.py uses.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ASSET_FEATURES = ["log_rv_d", "log_rv_w", "log_rv_m"]  # always present
OPTIONAL_ASSET_FEATURES = ["log_rs_neg"]               # used when rs_neg is available
MARKET_FEATURES = ["m_d", "m_w", "m_m"]                # date-level, identical across assets
VIX_FEATURE = "log_vix2"

# HAR windows (short, long) in calendar rows: (5, 22) trading days for equities,
# (7, 30) calendar days for markets that trade every day (crypto).
HAR_WINDOWS = {"equity": (5, 22), "crypto": (7, 30)}


def add_trading_index(df: pd.DataFrame) -> pd.DataFrame:
    """Attach `tidx`, the integer position of each date on the common calendar."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    cal = np.sort(out["date"].unique())
    out["tidx"] = np.searchsorted(cal, out["date"].to_numpy())
    return out.sort_values(["asset", "tidx"]).reset_index(drop=True)


def reindex_assets(df: pd.DataFrame) -> pd.DataFrame:
    """Put every asset on the common calendar between its first and last date.

    Missing days become rows with NaN measures, so positional rolling windows never
    mix non-adjacent days (a window that touches a gap yields NaN and is dropped later).
    """
    out = add_trading_index(df)
    cal = np.sort(out["date"].unique())
    parts = []
    for a, g in out.groupby("asset", sort=False):
        idx = np.arange(g["tidx"].min(), g["tidx"].max() + 1)
        gg = g.set_index("tidx").reindex(idx)
        gg["asset"] = a
        gg["date"] = cal[idx]
        parts.append(gg.rename_axis("tidx").reset_index())
    return pd.concat(parts, ignore_index=True).sort_values(["asset", "tidx"]).reset_index(drop=True)


def check_contiguous(df: pd.DataFrame) -> pd.Series:
    """Per asset, the number of missing calendar positions inside its sample."""
    def gaps(s: pd.Series) -> int:
        return int(s.max() - s.min() + 1 - s.nunique())
    return df.groupby("asset")["tidx"].apply(gaps)


def make_features(df: pd.DataFrame, vix: pd.Series | None = None,
                  windows: tuple[int, int] = HAR_WINDOWS["equity"]) -> pd.DataFrame:
    """Asset-level log-HAR features (+ log VIX^2 on a daily scale if given)."""
    out = reindex_assets(df)
    if (out["rv"] <= 0).any():
        raise ValueError("rv must be strictly positive (log is taken); drop or NaN zero days.")
    w, m = windows
    g = out.groupby("asset", sort=False)["rv"]
    out["log_rv_d"] = np.log(out["rv"])
    out["log_rv_w"] = np.log(g.transform(lambda s: s.rolling(w).mean()))
    out["log_rv_m"] = np.log(g.transform(lambda s: s.rolling(m).mean()))
    if "rs_neg" in out:
        out["log_rs_neg"] = np.log(out["rs_neg"].where(out["rs_neg"] > 0))
    if vix is not None:
        v = vix.copy()
        v.index = pd.to_datetime(v.index)
        # VIX is annualised % vol over 30 calendar days -> daily variance scale
        daily_var = (v / 100.0) ** 2 / 252.0
        out[VIX_FEATURE] = np.log(out["date"].map(daily_var))
    return out


def make_targets(df: pd.DataFrame, h: int) -> pd.DataFrame:
    """Add rv_fwd_{h} (mean RV over t+1..t+h, the quantity forecast) and y_{h} = log of it."""
    if h < 1:
        raise ValueError("h must be >= 1")
    out = df.sort_values(["asset", "tidx"]).copy()
    g = out.groupby("asset", sort=False)["rv"]
    fwd = g.transform(lambda s: s.shift(-1).rolling(h).mean().shift(-(h - 1)))
    out[f"rv_fwd_{h}"] = fwd
    out[f"y_{h}"] = np.log(fwd)
    return out


def universe_mask(df: pd.DataFrame, top: int | None = None, lookback: int = 30,
                  min_history: int = 250, volume_col: str = "quote_volume") -> pd.Series:
    """Boolean mask of rows in the research universe, using information up to t only.

    An asset is eligible at t if it has >= `min_history` calendar rows up to t; among
    eligible assets, the `top` with the highest trailing `lookback`-day mean volume
    (days t-lookback+1..t) are kept. `top=None` keeps all eligible assets.
    """
    age = df.groupby("asset", sort=False).cumcount() + 1
    ok = age >= min_history
    if top is None:
        return ok
    if volume_col not in df:
        raise KeyError(f"`{volume_col}` needed for a liquidity universe")
    vol = df.groupby("asset", sort=False)[volume_col].transform(
        lambda s: s.rolling(lookback, min_periods=lookback // 2).mean())
    score = vol.where(ok)
    rank = score.groupby(df["tidx"]).rank(ascending=False, method="first")
    return ok & (rank <= top)


def add_cross_section(df: pd.DataFrame, h: int,
                      demean_cols: list[str] | None = None) -> pd.DataFrame:
    """Date-level statistics over the rows present: m_*, M_h, U_h and *_dm features."""
    out = df.copy()
    by = out.groupby("tidx")
    out["m_d"] = by["log_rv_d"].transform("mean")
    out["m_w"] = by["log_rv_w"].transform("mean")
    out["m_m"] = by["log_rv_m"].transform("mean")
    out[f"M_{h}"] = by[f"y_{h}"].transform("mean")
    out[f"U_{h}"] = out[f"y_{h}"] - out[f"M_{h}"]
    cols = demean_cols if demean_cols is not None else (
        ASSET_FEATURES + [c for c in OPTIONAL_ASSET_FEATURES if c in out])
    for c in cols:
        out[f"{c}_dm"] = out[c] - by[c].transform("mean")
    return out


def default_feature_sets(df: pd.DataFrame) -> dict[str, list[str]]:
    """Feature lists per layout, depending on which columns exist."""
    asset = ASSET_FEATURES + [c for c in OPTIONAL_ASSET_FEATURES if c in df]
    has_vix = VIX_FEATURE in df
    common = MARKET_FEATURES + ([VIX_FEATURE] if has_vix else [])
    return {
        "ts": asset + ([VIX_FEATURE] if has_vix else []),
        "xs": asset,                      # market/VIX are constant within one date -> useless
        "panel": asset + common,
        "decomp": [f"{c}_dm" for c in asset],  # relative only; the level goes to the market model
        "har": ASSET_FEATURES,
        "market_har": MARKET_FEATURES,
    }
