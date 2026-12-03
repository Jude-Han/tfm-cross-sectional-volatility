#!/usr/bin/env python
"""Download Binance spot monthly kline zips from data.binance.vision (no account needed).

Standard library only. Resumable: existing files whose SHA-256 matches the published
.CHECKSUM are skipped. Missing months (symbol not yet listed / delisted) are skipped.

Run on your own machine (the Claude workspace cannot reach data.binance.vision):

    python scripts/download_binance.py                       # default universe, 5m, 2018-01..last month
    python scripts/download_binance.py --symbols BTCUSDT ETHUSDT --start 2020-01 --end 2020-12
    python scripts/download_binance.py --symbols-file my_symbols.txt --workers 8

Files land in data/raw/binance/<SYMBOL>/<SYMBOL>-5m-YYYY-MM.zip (git-ignored).
Expected size: a few hundred KB per symbol-month at 5m, roughly 1-2 GB for the default
list (not measured -- check free disk space first).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import hashlib
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = "https://data.binance.vision/data/spot/monthly/klines/{s}/{i}/{s}-{i}-{ym}.zip"

# Broad USDT list incl. coins later delisted or renamed (to limit survivorship bias);
# stablecoins excluded. Months that do not exist are skipped. The research universe is
# chosen later by trailing liquidity (features.universe_mask), not by this list.
DEFAULT_SYMBOLS = """
BTC ETH BNB XRP ADA SOL DOGE DOT LTC LINK BCH TRX ETC XLM AVAX MATIC POL ATOM UNI FIL
NEAR ALGO VET ICP EOS XTZ AAVE THETA XMR NEO DASH ZEC IOTA ONT QTUM BAT ZIL ENJ CHZ MANA
SAND AXS FTM EGLD HBAR KSM SUSHI COMP MKR SNX CRV YFI RUNE GRT 1INCH LUNA FTT APT ARB OP
SHIB PEPE SUI TON INJ SEI TIA WIF RNDR FET
""".split()
DEFAULT_SYMBOLS = [s + "USDT" for s in DEFAULT_SYMBOLS]


def months(start: str, end: str) -> list[str]:
    y, m = map(int, start.split("-"))
    ye, me = map(int, end.split("-"))
    out = []
    while (y, m) <= (ye, me):
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def last_full_month() -> str:
    first = dt.date.today().replace(day=1)
    prev = first - dt.timedelta(days=1)
    return f"{prev.year:04d}-{prev.month:02d}"


def fetch(url: str, retries: int = 3) -> bytes | None:
    for k in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            err = e
        except (urllib.error.URLError, TimeoutError) as e:
            err = e
        time.sleep(2 * (k + 1))
    raise RuntimeError(f"{url}: {err}")


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def one(symbol: str, interval: str, ym: str, out_dir: Path) -> str:
    url = BASE.format(s=symbol, i=interval, ym=ym)
    path = out_dir / symbol / f"{symbol}-{interval}-{ym}.zip"
    chk = fetch(url + ".CHECKSUM")
    if chk is None:
        return "missing"
    expected = chk.decode().split()[0]
    if path.exists() and sha256(path.read_bytes()) == expected:
        return "cached"
    data = fetch(url)
    if data is None:
        return "missing"
    if sha256(data) != expected:
        return "bad_checksum"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return "ok"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--symbols", nargs="*")
    p.add_argument("--symbols-file")
    p.add_argument("--interval", default="5m", choices=["1m", "5m"])
    p.add_argument("--start", default="2018-01")
    p.add_argument("--end", default=last_full_month())
    p.add_argument("--out", default="data/raw/binance")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()

    syms = a.symbols or (Path(a.symbols_file).read_text().split() if a.symbols_file else DEFAULT_SYMBOLS)
    jobs = [(s, a.interval, ym) for s in syms for ym in months(a.start, a.end)]
    out = Path(a.out)
    print(f"{len(syms)} symbols x {len(months(a.start, a.end))} months = {len(jobs)} files -> {out}/")
    counts: dict[str, int] = {}
    failed = []
    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(one, s, i, ym, out): (s, ym) for s, i, ym in jobs}
        for k, f in enumerate(cf.as_completed(futs), 1):
            try:
                st = f.result()
            except Exception as e:  # network error after retries
                st = "error"
                failed.append((*futs[f], str(e)))
            counts[st] = counts.get(st, 0) + 1
            if k % 200 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)}  {counts}", flush=True)
    if failed:
        print("errors (re-run to retry):", *failed[:20], sep="\n  ")
        sys.exit(1)


if __name__ == "__main__":
    main()
