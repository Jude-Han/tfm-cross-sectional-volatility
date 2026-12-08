"""Data loading: the realized-measure panel (VOLARE) and FRED VIX.

`load_panel` reads a single tidy CSV/Parquet in the standard layout. The panels written
by scripts/build_binance_panel.py and scripts/build_volare_panel.py already are.
"""
from __future__ import annotations

import io
import urllib.request
from pathlib import Path

import pandas as pd

STANDARD_COLUMNS = ["date", "asset", "rv", "rs_neg", "rs_pos", "bpv", "rq", "n_bars", "quote_volume"]

# VOLARE stocks CSV (realized_variance_stocks_*.csv): 5-minute measures.
# rv5_ss (subsampled) and rk (realized kernel) are alternatives for robustness checks.
VOLARE_COLUMN_MAP: dict[str, str] = {
    "symbol": "asset", "rv5": "rv", "rsn5": "rs_neg", "rsp5": "rs_pos", "bv5": "bpv", "rq5": "rq",
}

FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"


def load_panel(path: str | Path, column_map: dict[str, str] | None = None) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_parquet(path) if path.suffix in {".parquet", ".pq"} else pd.read_csv(path)
    df = df.rename(columns=column_map or VOLARE_COLUMN_MAP)
    missing = {"date", "asset", "rv"} - set(df.columns)
    if missing:
        raise KeyError(f"panel is missing columns {missing}; set the column map")
    df["date"] = pd.to_datetime(df["date"])
    keep = [c for c in STANDARD_COLUMNS if c in df.columns]
    df = df[keep].dropna(subset=["rv"])
    df = df.loc[df["rv"] > 0]
    return df.sort_values(["asset", "date"]).reset_index(drop=True)


def load_volare(path: str | Path, measure: str = "rv5") -> pd.DataFrame:
    """VOLARE stocks CSV -> standard panel. `measure` picks the RV column (rv5, rv5_ss, rk, ...).

    quote_volume is dollar volume (shares x close), so the liquidity universe also works here.
    """
    raw = pd.read_csv(path)
    cmap = dict(VOLARE_COLUMN_MAP)
    if measure != "rv5":
        cmap = {k: v for k, v in cmap.items() if v != "rv"} | {measure: "rv"}
    df = raw.rename(columns=cmap)
    df["quote_volume"] = raw["volume"] * raw["close_price"]
    df["date"] = pd.to_datetime(df["date"])
    keep = [c for c in STANDARD_COLUMNS if c in df.columns]
    df = df[keep].loc[df["rv"] > 0]
    return df.sort_values(["asset", "date"]).reset_index(drop=True)


def load_fred(series: str = "VIXCLS", path: str | Path | None = None) -> pd.Series:
    """Daily FRED series as a float Series indexed by date ('.' -> NaN, then dropped).

    Pass `path` to read a CSV downloaded by hand (e.g. data/raw/VIXCLS.csv).
    """
    if path is not None:
        raw = pd.read_csv(path)
    else:
        with urllib.request.urlopen(FRED_CSV.format(series=series), timeout=30) as r:
            raw = pd.read_csv(io.BytesIO(r.read()))
    date_col = raw.columns[0]
    s = pd.to_numeric(raw[series], errors="coerce")
    s.index = pd.to_datetime(raw[date_col])
    return s.dropna().rename(series)
