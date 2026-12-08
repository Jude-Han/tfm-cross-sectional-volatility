"""Binance spot klines -> daily realized measures.

Raw files: data.binance.vision monthly kline zips (one CSV inside, no header for spot;
a header row is tolerated). Columns:
    open_time, open, high, low, close, volume, close_time, quote_volume,
    count, taker_buy_base, taker_buy_quote, ignore
Timestamps are epoch milliseconds, and epoch MICROseconds for spot data from
2025-01-01 onward; both are handled by magnitude.

Daily measures on the UTC calendar day, from 5-minute log returns
r_k = log(C_k / C_{k-1}) (the previous bar may lie in the previous day: crypto
trades 24/7, so there is no overnight gap):
    rv     = sum r_k^2
    rs_pos = sum r_k^2 1{r_k > 0},  rs_neg = sum r_k^2 1{r_k < 0}
    bpv    = (pi/2) sum |r_k||r_{k-1}|
    rq     = (n/3) sum r_k^4
    n_bars = number of 5-minute bars observed (288 in a complete day)
    quote_volume = sum of quote-asset volume (USDT), used for universe selection
If a bar is missing, the next return spans the gap; days with coverage below
`min_coverage` are dropped (left as gaps, which features.reindex_assets fills with NaN).
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

KLINE_COLUMNS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
                 "quote_volume", "count", "taker_buy_base", "taker_buy_quote", "ignore"]
BARS_PER_DAY = {"1m": 1440, "5m": 288}


def _to_datetime(ts: pd.Series) -> pd.Series:
    ts = pd.to_numeric(ts)
    unit = np.where(ts > 1e14, "us", "ms")  # us from 2025-01 onward
    out = pd.Series(pd.NaT, index=ts.index, dtype="datetime64[ns]")
    for u in ("ms", "us"):
        m = unit == u
        if m.any():
            out[m] = pd.to_datetime(ts[m], unit=u)
    return out


def read_kline_zip(path: str | Path) -> pd.DataFrame:
    """Read one kline zip into a DataFrame with a UTC `time` (bar open) column."""
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith(".csv"))
        raw = z.read(name)
    df = pd.read_csv(io.BytesIO(raw), header=None, names=KLINE_COLUMNS)
    # tolerate a header row
    if not str(df.iloc[0, 0]).strip().lstrip("-").isdigit():
        df = df.iloc[1:]
    df["time"] = _to_datetime(df["open_time"])
    for c in ("open", "high", "low", "close", "quote_volume"):
        df[c] = pd.to_numeric(df[c])
    return df[["time", "open", "high", "low", "close", "quote_volume"]]


def daily_realized(bars: pd.DataFrame, interval: str = "5m", min_coverage: float = 0.9) -> pd.DataFrame:
    """Daily realized measures from bars of one symbol (any order, duplicates dropped)."""
    b = bars.drop_duplicates("time").sort_values("time")
    b = b.loc[b["close"] > 0]
    r = np.log(b["close"]).diff()
    day = b["time"].dt.floor("D")
    d = pd.DataFrame({"day": day, "r": r, "qv": b["quote_volume"]}).iloc[1:]
    d["r2"] = d["r"] ** 2
    d["r2_pos"] = d["r2"] * (d["r"] > 0)
    d["r2_neg"] = d["r2"] * (d["r"] < 0)
    absr = d["r"].abs()
    d["bp"] = absr * absr.shift(1).fillna(0.0)  # previous bar, may be previous day
    d["r4"] = d["r"] ** 4
    g = d.groupby("day")
    n = g.size()
    out = pd.DataFrame({
        "rv": g["r2"].sum(),
        "rs_pos": g["r2_pos"].sum(),
        "rs_neg": g["r2_neg"].sum(),
        "bpv": (np.pi / 2) * g["bp"].sum(),
        "rq": n / 3 * g["r4"].sum(),
        "n_bars": n,
        "quote_volume": g["qv"].sum(),
    })
    full = BARS_PER_DAY[interval]
    out = out.loc[(out["n_bars"] >= min_coverage * full) & (out["rv"] > 0)]
    return out.rename_axis("date").reset_index()


def build_symbol(symbol_dir: str | Path, interval: str = "5m", min_coverage: float = 0.9) -> pd.DataFrame:
    """All monthly zips of one symbol -> daily measures with an `asset` column."""
    symbol_dir = Path(symbol_dir)
    files = sorted(symbol_dir.glob(f"*-{interval}-*.zip"))
    if not files:
        return pd.DataFrame()
    bars = pd.concat([read_kline_zip(f) for f in files], ignore_index=True)
    out = daily_realized(bars, interval, min_coverage)
    out.insert(1, "asset", symbol_dir.name)
    return out


def split_on_gaps(panel: pd.DataFrame, max_gap_days: int = 7) -> pd.DataFrame:
    """Treat each stretch separated by a gap > `max_gap_days` as a separate asset.

    Tickers are sometimes reused for a different token (LUNAUSDT after the May-2022 collapse
    is the relaunched chain) or trading is suspended for months (FTTUSDT). Later segments
    get the suffix `~2`, `~3`, ... so no layout ever bridges the break.
    """
    out = panel.sort_values(["asset", "date"]).copy()
    gap = out.groupby("asset")["date"].diff().dt.days
    seg = (gap > max_gap_days).groupby(out["asset"]).cumsum().astype(int)
    out["asset"] = np.where(seg > 0, out["asset"] + "~" + (seg + 1).astype(str), out["asset"])
    return out.reset_index(drop=True)


def build_panel(raw_dir: str | Path, interval: str = "5m", min_coverage: float = 0.9,
                verbose: bool = True, max_gap_days: int | None = 7) -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    parts = []
    for sd in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        df = build_symbol(sd, interval, min_coverage)
        if verbose:
            span = f"{df['date'].min():%Y-%m-%d}..{df['date'].max():%Y-%m-%d}" if len(df) else "-"
            print(f"  {sd.name:<12} {len(df):>5} days  {span}")
        if len(df):
            parts.append(df)
    panel = pd.concat(parts, ignore_index=True)
    if max_gap_days is not None:
        panel = split_on_gaps(panel, max_gap_days)
    return panel.sort_values(["asset", "date"]).reset_index(drop=True)
