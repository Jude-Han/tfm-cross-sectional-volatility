#!/usr/bin/env python
"""Pooled LightGBM baseline (H4) on the same origin grid as run_pilot.py.

Methods written (merge with run_pilot outputs via scripts/merge_results.py):
    lgbm_panel_<refit>         target y_h (log RV), features = panel set (asset + market [+ VIX])
    lgbm_decomp_<refit>[_mvix] target U_h (relative part), features = decomp set; market part from
                               the same date-level market model as the TFM decomp (har / har-vix)
    har_asset, har_pooled      benchmarks, so the summary is self-contained

Example (equity, ~10 min on 2 CPUs):
python scripts/run_lgbm.py --panel data/processed/volare_stocks_panel.parquet --vix data/raw/VIXCLS.csv \
    --calendar equity --h 1 --step 5 --refit fixed,monthly --targets panel,decomp \
    --market-model har,har-vix --out results/lgbm_volare_s5
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import time

import numpy as np
import pandas as pd

from run_pilot import MARKET_SUFFIX, prepare, summarize
from tfm_xs_vol.baselines import har_forecast, market_forecast
from tfm_xs_vol.data import load_fred, load_panel
from tfm_xs_vol.features import HAR_WINDOWS, VIX_FEATURE, default_feature_sets
from tfm_xs_vol.gbm import fit_lgbm, training_rows
from tfm_xs_vol.metrics import qlike


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--panel", required=True)
    p.add_argument("--vix")
    p.add_argument("--calendar", choices=list(HAR_WINDOWS), default="equity")
    p.add_argument("--universe-top", type=int, default=None)
    p.add_argument("--min-history", type=int, default=250)
    p.add_argument("--h", type=int, default=1)
    p.add_argument("--step", type=int, default=5)
    p.add_argument("--start")
    p.add_argument("--end")
    p.add_argument("--L", type=int, default=120, help="only to place the origin grid as run_pilot does")
    p.add_argument("--har-window", type=int, default=630)
    p.add_argument("--refit", default="fixed,monthly", help="comma list: fixed, monthly")
    p.add_argument("--refit-every", type=int, default=22, help="trading days between monthly refits")
    p.add_argument("--train-window", type=int, default=None, help="rolling window in days (default expanding)")
    p.add_argument("--targets", default="panel,decomp")
    p.add_argument("--market-model", default="har")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stress-vix", type=float, default=30.0)
    p.add_argument("--out", default="results/lgbm")
    return p.parse_args()


def origin_grid(df, h, har_window, L, step, start=None, end=None):
    last = int(df["tidx"].max()) - h
    first = max(har_window, L) + h + 22  # identical to run_pilot.py
    origins = list(range(first, last + 1, step))
    cal = df.drop_duplicates("tidx").set_index("tidx")["date"]
    if start:
        origins = [o for o in origins if cal[o] >= pd.Timestamp(start)]
    if end:
        origins = [o for o in origins if cal[o] <= pd.Timestamp(end)]
    return origins


def run(df: pd.DataFrame, args) -> pd.DataFrame:
    h = args.h
    fs = default_feature_sets(df)
    targets = {"panel": (fs["panel"], f"y_{h}"), "decomp": (fs["decomp"], f"U_{h}")}
    targets = {k: v for k, v in targets.items() if k in args.targets.split(",")}
    market_models = [m for m in args.market_model.split(",") if m]
    origins = origin_grid(df, h, args.har_window, args.L, args.step, args.start, args.end)
    refits = [r for r in args.refit.split(",") if r]
    print(f"{len(origins)} origins, h={h}, targets={list(targets)}, refit={refits}", flush=True)

    recs, t0 = [], time.time()
    models: dict[tuple[str, str], tuple] = {}
    last_fit: dict[str, int] = {}
    n_fits = 0
    for k, t in enumerate(origins):
        recs.append(har_forecast(df, t, h, args.har_window).assign(method="har_asset"))
        recs.append(har_forecast(df, t, h, args.har_window, pooled=True).assign(method="har_pooled"))
        q = df.loc[df["tidx"] == t]
        mkt = {mm: market_forecast(df, t, h, args.har_window, model=mm) for mm in market_models}
        for refit in refits:
            due = refit not in last_fit or (refit == "monthly" and t - last_fit[refit] >= args.refit_every)
            if due:
                for tgt, (feats, ycol) in targets.items():
                    tr = training_rows(df, t, h, feats, ycol, args.train_window)
                    models[(refit, tgt)] = fit_lgbm(tr[feats].to_numpy(float), tr[ycol].to_numpy(float),
                                                    tr["tidx"].to_numpy(), seed=args.seed)
                    n_fits += 1
                last_fit[refit] = t
            for tgt, (feats, ycol) in targets.items():
                qq = q.dropna(subset=feats)
                if not len(qq):
                    continue
                model, s2 = models[(refit, tgt)]
                mu = model.predict(qq[feats].to_numpy(float))
                base = qq[["asset", "tidx"]]
                if tgt == "panel":
                    recs.append(base.assign(forecast=np.exp(mu + s2 / 2), method=f"lgbm_panel_{refit}"))
                else:
                    for mm, (M_hat, s2m) in mkt.items():
                        if np.isfinite(M_hat):
                            recs.append(base.assign(forecast=np.exp(M_hat + s2m / 2) * np.exp(mu + s2 / 2),
                                                    method=f"lgbm_decomp_{refit}{MARKET_SUFFIX[mm]}"))
        if (k + 1) % 50 == 0 or k + 1 == len(origins):
            print(f"  {k + 1}/{len(origins)} origins | {n_fits} fits | {(time.time() - t0) / 60:.1f} min", flush=True)

    fc = pd.concat([r for r in recs if len(r)], ignore_index=True)
    truth = df[["asset", "tidx", "date", f"rv_fwd_{h}"] + ([VIX_FEATURE] if VIX_FEATURE in df else [])]
    fc = fc.merge(truth, on=["asset", "tidx"], how="left").rename(columns={f"rv_fwd_{h}": "realized"})
    fc["qlike"] = qlike(fc["realized"], fc["forecast"])
    return fc


def main():
    args = parse_args()
    df = load_panel(args.panel)
    vix = load_fred("VIXCLS", args.vix) if args.vix else None
    df = prepare(df, vix, args.h, args.calendar, args.universe_top, args.min_history)
    fc = run(df, args)
    summ = summarize(fc, args.h, args.stress_vix)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fc.to_csv(out / f"forecasts_h{args.h}.csv", index=False)
    summ.to_csv(out / f"summary_h{args.h}.csv", index=False)
    with pd.option_context("display.width", 140, "display.float_format", "{:.4f}".format):
        print(summ)
    print(f"saved to {out}/")


if __name__ == "__main__":
    main()
