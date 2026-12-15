# Market Level and Relative Risk: Tabular Foundation Models for Cross-Sectional Realized Volatility Forecasting

Code for the paper of the same title (Joonhyung Han, Seoul National University). Paper: [`paper/main.pdf`](paper/main.pdf) · LaTeX source: [`paper/`](paper/).

**Research question.** With the same TFM weights, how does realized-volatility forecasting performance change with *which rows* form the context (time series / cross-section / panel / market–relative decomposition)? Can a TFM, which needs no training and only swaps its context every day, overturn the finding that "a daily re-estimated HAR beats ML" (HARd to Beat)?

**Data.** (1) A daily 5-minute RV panel built from Binance spot 5-minute klines (data.binance.vision): 73 coins (including split series), 2018-01 to 2026-10, UTC days, HAR windows of 7 and 30 days. (2) VOLARE 5-minute RV for 40 US stocks, 2015-01 to 2026-10, plus FRED VIX.

Design details: [`docs/experiment_design.md`](docs/experiment_design.md) · Related work: [`docs/literature.md`](docs/literature.md) · Data: [`data/README.md`](data/README.md) · Results: [`docs/results.md`](docs/results.md) · Paper draft: [`paper/`](paper/)

## Four row layouts

At forecast origin t and horizon h, a row (j, s) may enter the context only if **tidx(s) + h ≤ t** (its target has already been observed).

| Layout | Context rows | Intuition |
|---|---|---|
| `ts` | the last W days of asset i | look only at one asset's past |
| `xs` | all assets on the last settled day (t−h) | assets that went through the same day |
| `panel` | the last L days × all assets | the two combined |
| `decomp` | the same rows as panel, target = relative level U across assets | market level M from a time-series model, relative level U from the TFM |

`y = log(mean RV_{t+1..t+h})` decomposes exactly as `y = M + U` (M: cross-sectional mean, U: relative level across assets).

## Structure

```
tfm-cross-sectional-volatility/
├── src/tfm_xs_vol/
│   ├── binance.py     # kline zip → daily RV, RS±, BPV, RQ, turnover (handles ms/µs timestamps)
│   ├── data.py        # panel and FRED VIX loading
│   ├── features.py    # HAR features, h-step targets, liquidity universe, M/U decomposition
│   ├── contexts.py    # leakage-free context construction (ts/xs/panel/decomp)
│   ├── baselines.py   # Log-HAR (per asset and pooled, re-estimated daily), market-level models
│   ├── gbm.py         # LightGBM baselines (mean + Gaussian, quantile)
│   ├── tfm.py         # TabPFN/TabICL quantile adapters, E[exp(Y)]
│   ├── metrics.py     # QLIKE, Diebold–Mariano (HAC + HLN)
│   └── synthetic.py   # synthetic panel for tests
├── scripts/
│   ├── download_binance.py     # raw data download (standard library only)
│   ├── build_binance_panel.py  # zip → data/processed/binance_panel.parquet
│   ├── build_volare_panel.py   # VOLARE csv → data/processed/volare_stocks_panel.parquet
│   ├── run_pilot.py            # TFM / OLS / HAR experiments
│   ├── run_lgbm.py             # LightGBM baselines
│   ├── make_figures.py         # figures for docs/results.md → docs/figures/
│   └── make_paper_figures.py   # print-sized figures for the paper → paper/figures/
├── tests/                 # unit tests: leakage, decomposition, universe, Binance conversion, LightGBM
├── docs/
├── paper/                 # ICAIF-style (ACM sigconf) paper draft
├── data/                  # raw/, processed/ — not tracked by git
├── notebooks/
└── results/               # experiment outputs — not tracked by git
```

## Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
which python                           # should be …/<repo>/.venv/bin/python
python -m pip install -e ".[dev]"     # core + tests
python -m pip install -e ".[tfm]"     # TabPFN, TabICL (includes PyTorch, large)
python -m pip install -e ".[ts,gbm]"  # optional: Chronos-2, LightGBM
python -m pytest                       # all tests should pass
```

Plain `pytest`/`pip` may run the copies outside the venv (e.g. Homebrew Python). Always use the `python -m ...` form.

TabPFN weights from 2.5 onwards are **gated** Hugging Face models. Accept the terms at https://huggingface.co/Prior-Labs/tabpfn_3_5 and run `hf auth login`. (Non-commercial licence; research use is allowed.) TabICLv2 has a permissive licence and downloads automatically.

## Running

```bash
# 0) pipeline check (synthetic data, no TFM needed, about 10 s)
python scripts/run_pilot.py --synthetic --models ols --modes ts,xs,panel,decomp

# 1) download raw data (on your own machine; re-running resumes)
python scripts/download_binance.py

# 2) build the daily RV panel
python scripts/build_binance_panel.py

# 3) pilot: top-30 liquid coins, h=1, every 5th day, TabPFN
python scripts/run_pilot.py --panel data/processed/binance_panel.parquet --calendar crypto \
    --universe-top 30 --har-window 912 --models tabpfn --modes ts,panel,decomp --h 1 --step 5

# equity version (VOLARE + VIX). decomp market-level model: har (default) / har-vix — with both, U is predicted once
python scripts/build_volare_panel.py
python scripts/run_pilot.py --panel data/processed/volare_stocks_panel.parquet --vix data/raw/VIXCLS.csv \
    --calendar equity --models tabpfn --modes ts,panel,decomp --market-model har,har-vix --h 1 --step 5
```

`decomp` results are saved per market model as `<model>_decomp` (market HAR) and `<model>_decomp_mvix` (market HAR-VIX).

Output: `results/pilot/forecasts_h{h}.csv`, `summary_h{h}.csv` — QLIKE, loss ratio against per-asset Log-HAR, DM tests, and the loss ratio in stress periods (days in the top 10% of market RV; VIX>30 when VIX is available).

## Status

- [x] Core modules, leakage and universe tests, synthetic-data pilot
- [x] Binance downloader and converter (ms/µs, header and missing-bar handling checked on fake zips)
- [x] Real Binance raw data downloaded → panel built (73 series, gap splitting applied)
- [x] VOLARE 40-stock equity panel built
- [x] Real-data baselines: HAR + OLS substitute models (`results/baselines_ols/`)
- [x] TabPFN adapter checked with real weights (TabPFN v2.5, MPS)
- [x] Equities + VIX: TabPFN panel and decomp, h=1, every 5th day (`results/tabpfn_volare_s5*`)
- [x] OLS and HAR at h=5 and 22 (`results/ols_volare_s5_L120_h{5,22}/`)
- [x] LightGBM baseline (fixed and monthly refits), h=1, 5, 22 (`scripts/run_lgbm.py`, `results/lgbm_volare_s5_h*/`)
- [x] Results write-up: [`docs/results.md`](docs/results.md), tables in `docs/tables/`, figures in `docs/figures/`
- [x] TabPFN decomp h=5 (L=120 and L=250), quantile LightGBM baseline, distributional evaluation
- [x] Paper draft (ICAIF / ACM sigconf): [`paper/`](paper/)
- [ ] TabPFN ts, TabICL
- [ ] N×L ablation (H2), unseen assets (H5), Chronos-2 market model

LightGBM baseline (equities, h=1, about 10 minutes on 2 cores):

```bash
python scripts/run_lgbm.py --panel data/processed/volare_stocks_panel.parquet --vix data/raw/VIXCLS.csv \
    --calendar equity --h 1 --step 5 --refit fixed,monthly --targets panel,decomp \
    --market-model har,har-vix --out results/lgbm_volare_s5_h1
```
