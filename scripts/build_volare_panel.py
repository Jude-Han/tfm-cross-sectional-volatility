#!/usr/bin/env python
"""VOLARE stocks CSV -> data/processed/volare_stocks_panel.parquet

    python scripts/build_volare_panel.py
    python scripts/build_volare_panel.py --measure rv5_ss     # robustness: subsampled 5-min RV
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without `pip install -e .`

import argparse

from tfm_xs_vol.data import load_volare


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=None, help="default: newest data/raw/realized_variance_stocks_*/*.csv")
    p.add_argument("--measure", default="rv5", help="rv5 | rv5_ss | rv1 | rk | ...")
    p.add_argument("--out", default="data/processed/volare_stocks_panel.parquet")
    a = p.parse_args()

    csv = a.csv or sorted(Path("data/raw").glob("realized_variance_stocks_*/*.csv"))[-1]
    df = load_volare(csv, a.measure)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"{csv} [{a.measure}] -> {out}: {df['asset'].nunique()} assets, {len(df)} rows, "
          f"{df['date'].min():%Y-%m-%d}..{df['date'].max():%Y-%m-%d}")


if __name__ == "__main__":
    main()
