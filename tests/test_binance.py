"""Binance builder on fake zips that mimic data.binance.vision (ms and us timestamps, header or not)."""
import io
import zipfile

import numpy as np
import pandas as pd

from tfm_xs_vol.binance import build_panel, daily_realized, read_kline_zip


def fake_month(path, symbol, start, n_days, unit="ms", header=False, drop_bars=0, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.date_range(start, periods=288 * n_days, freq="5min")
    r = rng.normal(0, 0.002, len(t))
    close = 100 * np.exp(np.cumsum(r))
    scale = 1_000 if unit == "ms" else 1_000_000
    ot = ((t - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)).to_numpy() * scale
    df = pd.DataFrame({"open_time": ot, "open": close, "high": close * 1.001, "low": close * 0.999,
                       "close": close, "volume": 1.0, "close_time": ot + 299 * scale // 300,
                       "quote_volume": 1000.0, "count": 10, "tb": 0.5, "tq": 500.0, "ignore": 0})
    if drop_bars:
        df = df.drop(df.index[100:100 + drop_bars])
    buf = io.StringIO()
    df.to_csv(buf, index=False, header=header)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(path.stem + ".csv", buf.getvalue())
    return close


def test_read_ms_us_header(tmp_path):
    fake_month(tmp_path / "A" / "A-5m-2024-12.zip", "A", "2024-12-01", 2, unit="ms")
    fake_month(tmp_path / "B" / "B-5m-2025-01.zip", "B", "2025-01-01", 2, unit="us", header=True)
    a = read_kline_zip(tmp_path / "A" / "A-5m-2024-12.zip")
    b = read_kline_zip(tmp_path / "B" / "B-5m-2025-01.zip")
    assert a["time"].iloc[0] == pd.Timestamp("2024-12-01") and len(a) == 576
    assert b["time"].iloc[0] == pd.Timestamp("2025-01-01") and len(b) == 576


def test_daily_measures_match_definition(tmp_path):
    f = tmp_path / "X" / "X-5m-2024-03.zip"
    close = fake_month(f, "X", "2024-03-01", 3)
    d = daily_realized(read_kline_zip(f))
    r = np.diff(np.log(close))
    day2 = r[288 - 1: 2 * 288 - 1]  # returns of bars opening on day 2 (first uses day-1 close)
    row = d.loc[d["date"] == "2024-03-02"].iloc[0]
    assert np.isclose(row["rv"], (day2 ** 2).sum())
    assert np.isclose(row["rs_pos"] + row["rs_neg"], row["rv"])
    assert row["n_bars"] == 288


def test_coverage_filter_and_panel(tmp_path):
    fake_month(tmp_path / "AUSDT" / "AUSDT-5m-2024-01.zip", "A", "2024-01-01", 4, drop_bars=60)
    fake_month(tmp_path / "BUSDT" / "BUSDT-5m-2024-01.zip", "B", "2024-01-01", 4, seed=1)
    p = build_panel(tmp_path, verbose=False)
    # day 1 of A lost 60 of 288 bars (< 90% coverage) -> dropped
    assert set(p["asset"]) == {"AUSDT", "BUSDT"}
    assert "2024-01-01" not in p.loc[p["asset"] == "AUSDT", "date"].dt.strftime("%Y-%m-%d").tolist()
    assert (p["rv"] > 0).all()


def test_load_panel_keeps_volume(tmp_path):
    from tfm_xs_vol.data import load_panel
    fake_month(tmp_path / "raw" / "AUSDT" / "AUSDT-5m-2024-01.zip", "A", "2024-01-01", 3)
    build_panel(tmp_path / "raw", verbose=False).to_parquet(tmp_path / "p.parquet")
    df = load_panel(tmp_path / "p.parquet")
    assert {"quote_volume", "rs_neg", "n_bars"} <= set(df.columns)


def test_split_on_gaps():
    from tfm_xs_vol.binance import split_on_gaps
    d = pd.DataFrame({"date": pd.to_datetime(["2022-05-10", "2022-05-11", "2022-06-01", "2022-06-02",
                                              "2022-05-10", "2022-05-12"]),
                      "asset": ["L", "L", "L", "L", "B", "B"], "rv": 1.0})
    s = split_on_gaps(d, max_gap_days=7)
    assert sorted(s["asset"].unique()) == ["B", "L", "L~2"]
    assert (s.loc[s["asset"] == "L~2", "date"] >= "2022-06-01").all()
