#!/usr/bin/env python
"""data/raw/binance/<SYMBOL>/*.zip  ->  data/processed/binance_panel.parquet

    python scripts/build_binance_panel.py
    python scripts/build_binance_panel.py --raw data/raw/binance --min-coverage 0.9
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without `pip install -e .`

import argparse
from pathlib import Path

from tfm_xs_vol.binance import build_panel


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw/binance")
    p.add_argument("--interval", default="5m", choices=["1m", "5m"])
    p.add_argument("--min-coverage", type=float, default=0.9,
                   help="drop days with fewer than this share of bars")
    p.add_argument("--max-gap-days", type=int, default=7,
                   help="split an asset into separate segments at gaps longer than this")
    p.add_argument("--out", default="data/processed/binance_panel.parquet")
    a = p.parse_args()

    print(f"building daily realized measures from {a.raw}/")
    panel = build_panel(a.raw, a.interval, a.min_coverage, max_gap_days=a.max_gap_days)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(out, index=False)
    print(f"{panel['asset'].nunique()} assets, {len(panel)} asset-days, "
          f"{panel['date'].min():%Y-%m-%d}..{panel['date'].max():%Y-%m-%d} -> {out}")


if __name__ == "__main__":
    main()
