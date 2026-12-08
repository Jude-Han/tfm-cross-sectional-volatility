#!/usr/bin/env python
"""Merge forecast files from several runs (chunks, or different modes) and summarize them together.

    python scripts/merge_results.py results/tabpfn_ts_2017 results/tabpfn_ts_2020 ... --out results/tabpfn_ts_s5
    python scripts/merge_results.py results/tabpfn_volare_s5 results/tabpfn_volare_s5_panel results/tabpfn_ts_s5 \\
        --out results/tabpfn_volare_s5_all

Each argument is a run directory (forecasts_h{h}.csv inside) or a CSV path. Rows duplicated across
runs (e.g. the HAR baselines every run recomputes) are kept once. Writes forecasts_h{h}.csv and
summary_h{h}.csv to --out; the summary uses only (asset, date) pairs present for every method.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse

import pandas as pd

from run_pilot import summarize


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("inputs", nargs="+")
    p.add_argument("--h", type=int, default=1)
    p.add_argument("--stress-vix", type=float, default=30.0)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    frames = []
    for x in a.inputs:
        path = Path(x)
        f = path / f"forecasts_h{a.h}.csv" if path.is_dir() else path
        df = pd.read_csv(f)
        print(f"  {f}: {df['tidx'].nunique()} origins, methods {sorted(df['method'].unique())}")
        frames.append(df)
    fc = pd.concat(frames, ignore_index=True).drop_duplicates(["asset", "tidx", "method"])
    summ = summarize(fc, a.h, a.stress_vix)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fc.to_csv(out / f"forecasts_h{a.h}.csv", index=False)
    summ.to_csv(out / f"summary_h{a.h}.csv", index=False)
    with pd.option_context("display.width", 160, "display.float_format", "{:.4f}".format):
        print(summ)
    print(f"merged {fc['tidx'].nunique()} origins -> {out}/")


if __name__ == "__main__":
    main()
