#!/usr/bin/env python
"""Pilot experiment: h-step realized-variance forecasts under the row layouts vs Log-HAR.

Examples
--------
# dry run on synthetic data, no TFM needed (a few seconds)
python scripts/run_pilot.py --synthetic --models ols --modes ts,panel,decomp

# crypto pilot (after scripts/download_binance.py and scripts/build_binance_panel.py)
python scripts/run_pilot.py --panel data/processed/binance_panel.parquet --calendar crypto \
    --universe-top 30 --models tabpfn --modes ts,panel,decomp --h 1 --step 5

# equity panel with VIX
python scripts/run_pilot.py --panel data/processed/<panel>.parquet --vix data/raw/VIXCLS.csv ...
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without `pip install -e .`

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from tfm_xs_vol.baselines import MARKET_MODELS, har_forecast, market_forecast
from tfm_xs_vol.contexts import ContextSpec, build_context
from tfm_xs_vol.data import load_fred, load_panel
from tfm_xs_vol.features import (HAR_WINDOWS, VIX_FEATURE, add_cross_section, default_feature_sets,
                                 make_features, make_targets, universe_mask)
from tfm_xs_vol.metrics import dm_test, qlike
from tfm_xs_vol.synthetic import make_panel
from tfm_xs_vol.tfm import expected_exp, make_model, midpoint_levels, predict_quantiles

BENCH = "har_asset"
MARKET_SUFFIX = {"har": "", "har-vix": "_mvix"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--panel", help="tidy panel file (csv/parquet) with date, asset, rv[, rs_neg, ...]")
    src.add_argument("--synthetic", action="store_true", help="use the synthetic panel")
    p.add_argument("--vix", help="VIXCLS csv from FRED (omit to run without VIX)")
    p.add_argument("--vix-download", action="store_true", help="download VIXCLS from FRED")
    p.add_argument("--calendar", choices=list(HAR_WINDOWS), default="equity",
                   help="HAR windows: equity (5,22) trading days, crypto (7,30) calendar days")
    p.add_argument("--universe-top", type=int, default=None,
                   help="keep the N most liquid assets each day (trailing 30-day quote volume)")
    p.add_argument("--min-history", type=int, default=250, help="days of history before an asset is eligible")
    p.add_argument("--h", type=int, default=1)
    p.add_argument("--step", type=int, default=5, help="evaluate every `step`-th trading day")
    p.add_argument("--start", help="only origins on/after this date (YYYY-MM-DD); the step grid stays fixed")
    p.add_argument("--end", help="only origins on/before this date (YYYY-MM-DD); use with --start to run in chunks")
    p.add_argument("--models", default="tabpfn", help="comma list: tabpfn,tabicl,ols")
    p.add_argument("--modes", default="ts,panel,decomp", help="comma list: ts,xs,panel,decomp")
    p.add_argument("--W", type=int, default=1000, help="history length for ts layout")
    p.add_argument("--L", type=int, default=250, help="lookback days for panel/decomp")
    p.add_argument("--market-model", default="har",
                   help="comma list of market models for decomp: har, har-vix (needs --vix). "
                        "Each gives its own method name: <model>_decomp, <model>_decomp_mvix. "
                        "The relative part U is predicted once and shared.")
    p.add_argument("--har-window", type=int, default=630)
    p.add_argument("--K", type=int, default=49, help="number of mid-point quantile levels")
    p.add_argument("--device", default=None, help="TFM device: auto (default) | mps | cpu | cuda")
    p.add_argument("--n-estimators", type=int, default=None,
                   help="TFM ensemble size (library default if omitted; smaller = faster)")
    p.add_argument("--checkpoint-every", type=int, default=10, help="write partial forecasts every N origins")
    p.add_argument("--save-quantiles", action="store_true",
                   help="also save the K predictive quantiles of the log target per row "
                        "(quantiles_h{h}.parquet; for decomp with the market mean/variance) "
                        "for calibration / VaR evaluation")
    p.add_argument("--max-assets", type=int, default=None)
    p.add_argument("--stress-vix", type=float, default=30.0,
                   help="VIX level defining the stress slice (without VIX: top 10%% of market RV days)")
    p.add_argument("--out", default="results/pilot")
    return p.parse_args()


def prepare(df: pd.DataFrame, vix: pd.Series | None, h: int, calendar: str = "equity",
            top: int | None = None, min_history: int = 250) -> pd.DataFrame:
    df = make_features(df, vix, windows=HAR_WINDOWS[calendar])
    df = make_targets(df, h)
    df = df.loc[universe_mask(df, top=top, min_history=min_history)]
    df = add_cross_section(df, h)
    print(f"panel: {df['asset'].nunique()} assets, {df['tidx'].nunique()} days, "
          f"{df.groupby('tidx')['asset'].size().median():.0f} assets/day (median)")
    return df


def run(df: pd.DataFrame, args) -> pd.DataFrame:
    h, levels = args.h, midpoint_levels(args.K)
    fs = default_feature_sets(df)
    tfm_kwargs = {}
    if args.device:
        tfm_kwargs["device"] = args.device
    if args.n_estimators:
        tfm_kwargs["n_estimators"] = args.n_estimators
    models = {m: make_model(m, **({} if m == "ols" else tfm_kwargs)) for m in args.models.split(",") if m}
    modes = [m for m in args.modes.split(",") if m]
    market_models = [m for m in args.market_model.split(",") if m]
    bad = set(market_models) - set(MARKET_MODELS)
    if bad:
        raise SystemExit(f"unknown --market-model {bad}; choose from {MARKET_MODELS}")
    if "har-vix" in market_models and VIX_FEATURE not in df:
        raise SystemExit("--market-model har-vix needs --vix (no VIX for crypto)")

    last = int(df["tidx"].max()) - h  # targets must be observed
    first = max(args.har_window, args.L) + h + 22  # ts uses whatever history (<= W) exists
    # The grid range(first, last, step) never moves, so chunked runs (--start/--end) and runs
    # with different modes share exactly the same origins and can be paired / merged later.
    origins = list(range(first, last + 1, args.step))
    cal = df.drop_duplicates("tidx").set_index("tidx")["date"]
    if args.start:
        origins = [o for o in origins if cal[o] >= pd.Timestamp(args.start)]
    if args.end:
        origins = [o for o in origins if cal[o] <= pd.Timestamp(args.end)]
    if not origins:
        raise SystemExit(f"no forecast origins: need > {first + h} trading days, panel has {last + h + 1}")
    print(f"{len(origins)} origins, h={h}, models={list(models)}, modes={modes}", flush=True)
    if any(m != "ols" for m in models):
        import torch
        print(f"torch {torch.__version__}: mps={torch.backends.mps.is_available()} "
              f"cuda={torch.cuda.is_available()}  (device={args.device or 'auto'})", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    recs: list[pd.DataFrame] = []
    qrecs: list[pd.DataFrame] = []
    qcols = [f"q{k:02d}" for k in range(len(levels))]

    def keep_q(keys: pd.DataFrame, Q: np.ndarray, method: str, target: str, M_hat=np.nan, s2m=np.nan) -> None:
        """Quantiles of the log target (y, or U for decomp) for the rows in `keys`."""
        if args.save_quantiles:
            qrecs.append(pd.concat([keys[["asset", "tidx"]].reset_index(drop=True),
                                    pd.DataFrame(np.asarray(Q, dtype=np.float32), columns=qcols)], axis=1)
                         .assign(method=method, target=target, M_hat=M_hat, s2m=s2m))

    def write_q(name: str) -> None:
        if args.save_quantiles and qrecs:
            pd.concat(qrecs, ignore_index=True).to_parquet(out / name, index=False)

    t0 = time.time()
    for k, t in enumerate(origins):
        recs.append(har_forecast(df, t, h, args.har_window).assign(method="har_asset"))
        recs.append(har_forecast(df, t, h, args.har_window, pooled=True).assign(method="har_pooled"))
        for mname, model in models.items():
            for mode in modes:
                method = f"{mname}_{mode}"
                if mode == "ts":
                    rows = []
                    for a in df.loc[df["tidx"] == t, "asset"].unique():
                        ctx = build_context(df, t, ContextSpec("ts", h, W=args.W), fs["ts"], asset=a)
                        if len(ctx.y_ctx) < 50 or not len(ctx.X_q):
                            continue
                        Q = predict_quantiles(model, ctx.X_ctx, ctx.y_ctx, ctx.X_q, levels)
                        rows.append({"asset": a, "tidx": t, "forecast": float(expected_exp(Q)[0])})
                        keep_q(pd.DataFrame({"asset": [a], "tidx": [t]}), Q[:1], method, "y")
                    recs.append(pd.DataFrame(rows).assign(method=method))
                    continue
                spec = ContextSpec(mode, h, L=args.L)
                ctx = build_context(df, t, spec, fs[mode])
                if len(ctx.y_ctx) < 10 or not len(ctx.X_q):
                    continue
                Q = predict_quantiles(model, ctx.X_ctx, ctx.y_ctx, ctx.X_q, levels)
                if mode == "decomp":
                    eU = expected_exp(Q)
                    for mm in market_models:
                        M_hat, s2 = market_forecast(df, t, h, args.har_window, model=mm)
                        if not np.isfinite(M_hat):
                            continue
                        f = np.exp(M_hat + s2 / 2) * eU
                        recs.append(ctx.q_rows[["asset", "tidx"]].assign(
                            forecast=f, method=method + MARKET_SUFFIX[mm]))
                        keep_q(ctx.q_rows, Q, method + MARKET_SUFFIX[mm], "U", M_hat, s2)
                    continue
                f = expected_exp(Q)
                recs.append(ctx.q_rows[["asset", "tidx"]].assign(forecast=f, method=method))
                keep_q(ctx.q_rows, Q, method, "y")
        el = time.time() - t0
        eta = el / (k + 1) * (len(origins) - k - 1)
        print(f"  {k + 1}/{len(origins)} origins | {el / 60:.1f} min elapsed | "
              f"{el / (k + 1):.1f} s/origin | ETA {eta / 60:.1f} min", flush=True)
        if (k + 1) % args.checkpoint_every == 0:
            pd.concat([r for r in recs if len(r)], ignore_index=True).to_csv(
                out / f"forecasts_h{h}.partial.csv", index=False)
            write_q(f"quantiles_h{h}.partial.parquet")

    write_q(f"quantiles_h{h}.parquet")
    fc = pd.concat([r for r in recs if len(r)], ignore_index=True)
    truth = df[["asset", "tidx", "date", f"rv_fwd_{h}"] + ([VIX_FEATURE] if VIX_FEATURE in df else [])]
    fc = fc.merge(truth, on=["asset", "tidx"], how="left").rename(columns={f"rv_fwd_{h}": "realized"})
    fc["qlike"] = qlike(fc["realized"], fc["forecast"])
    return fc


def summarize(fc: pd.DataFrame, h: int, stress_vix: float) -> pd.DataFrame:
    # compare methods on the common (asset, date) set only
    wide = fc.pivot_table(index=["asset", "tidx"], columns="method", values="qlike").dropna()
    out = []
    bench_asset = wide[BENCH].groupby(level="asset").mean()
    # stress slice (reporting only, classified ex post): VIX > level, else top 10% market-RV days
    if VIX_FEATURE in fc:
        v = fc.drop_duplicates("tidx").set_index("tidx")[VIX_FEATURE]
        vix_level = 100 * np.sqrt(np.exp(v) * 252)
        stress = vix_level[vix_level > stress_vix].index
    else:
        mkt = np.log(fc.groupby("tidx")["realized"].mean())
        stress = mkt[mkt >= mkt.quantile(0.9)].index
    n_per_asset = wide[BENCH].groupby(level="asset").size()
    big = n_per_asset[n_per_asset >= 20].index  # per-asset ratios are noise for assets with few obs
    for m in wide.columns:
        per_asset_ratio = (wide[m].groupby(level="asset").mean() / bench_asset).loc[big].mean()
        d_by_date = (wide[m] - wide[BENCH]).groupby(level="tidx").mean()
        dm = dm_test(d_by_date.to_numpy(), np.zeros(len(d_by_date)), h) if m != BENCH else {"stat": np.nan, "pvalue": np.nan}
        row = {"method": m, "qlike_mean": wide[m].mean(),
               "ratio_pooled": wide[m].mean() / wide[BENCH].mean(),
               "ratio_vs_har_asset": per_asset_ratio,
               "dm_stat": dm["stat"], "dm_p": dm["pvalue"], "n_obs": len(wide)}
        if stress is not None and len(stress):
            sw = wide.loc[wide.index.get_level_values("tidx").isin(stress)]
            row["stress_ratio"] = sw[m].mean() / sw[BENCH].mean() if len(sw) else np.nan
        out.append(row)
    return pd.DataFrame(out).sort_values("ratio_pooled").reset_index(drop=True)


def main():
    args = parse_args()
    if args.synthetic:
        df, vix = make_panel()
    else:
        df = load_panel(args.panel)
        vix = load_fred("VIXCLS", args.vix) if args.vix else (load_fred("VIXCLS") if args.vix_download else None)
    if args.max_assets:
        keep = sorted(df["asset"].unique())[: args.max_assets]
        df = df.loc[df["asset"].isin(keep)]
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
