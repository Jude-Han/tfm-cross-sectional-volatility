# Experiment design: cross-sectional formulation of volatility forecasting with TFMs

## 1. Motivation

- Pooling many assets improves realized-volatility forecasts (Bollerslev et al., 2018; Zhang et al., 2024). A model trained on the pooled data also holds up on assets it has not seen.
- Market volatility is a key driver of individual-asset volatility (market-HAR).
- In a 1,445-stock study (Audrino & Chassot, "HARd to Beat"), HAR was re-estimated daily on a 630-day rolling window while the ML models used a fixed training window, and a properly fitted HAR matched or beat ML. Less frequent re-estimation cost a lot of accuracy.
- **A TFM has no training step, so swapping the context every day is the same as re-estimating every day.** TFMs do not have this constraint in the first place.
- TFMs work well when rows are exchangeable and are weak at extrapolating beyond the range of the context targets → laying out rows along the asset axis rather than the time axis is closer to the pretraining assumptions.
- Within our search, we found no study applying TFMs to panel volatility forecasting.

## 2. Formulation

Asset i, date t, horizon h:

- target  `y_{i,t}^{(h)} = log( (1/h) Σ_{k=1..h} RV_{i,t+k} )`
- features `x_{i,t} = (log RV_d, log RV_w, log RV_m, log RS⁻, log VIX², m_d, m_w, m_m)`
- decomposition `y = M + U`, `M_t^{(h)} = mean_j y_{j,t}^{(h)}`, `U = y − M`
- **Leakage rule**: row (j,s) may be used in the context only if `tidx(s) + h ≤ t`.

| Layout | Context | Rows |
|---|---|---|
| ts | same asset, t−h−W < s ≤ t−h | W |
| xs | all assets, s = t−h | N |
| panel | all assets, t−h−L < s ≤ t−h | N·L |
| decomp | panel rows, target U, cross-sectionally demeaned features. M from a market HAR (or Chronos-2) | N·L |

**Why decomp.** On crisis days every query feature jumps outside the range of the context (extrapolation). The market level M is left to a one-dimensional time-series model, and the TFM learns only the relative level U, whose distribution is stable.

**Converting to a variance forecast.** The TFM returns quantiles of the log target. `E[RV] = E[exp Y] ≈ mean_k exp(Q(q_k))`, q_k = (k−½)/K. In decomp: `exp(M̂ + s²_M/2) · E[exp U]` (assuming M and U are independent).

## 3. Hypotheses

- H1 pooling: panel > ts
- H2 row budget: with N·L fixed (e.g. 10×1000, 20×500, 40×250), more assets is better
- H3 stress: with VIX>30, decomp degrades less than panel (evidence for the extrapolation diagnosis)
- H4 re-estimation: TFM with a daily context update ≥ daily re-estimated HAR > LightGBM with a fixed window
- H5 universality: performance holds when an asset left out of the context is used as the query

## 4. Data and models

**Main data: Binance spot 5-minute klines → daily 5-minute RV** (used instead of VOLARE while VOLARE access was pending).

- True RV (no debate over proxy noise), public with no authentication, from 2018, dozens of assets.
- A strong common factor centred on BTC → a good setting to see the effect of the M/U decomposition.
- Several stress episodes: 2020-03, 2021-05, 2022-05 (LUNA), 2022-11 (FTX).
- Differences from equities:
  - 24/7 trading → UTC days, no overnight return, HAR windows of (7, 30) days (`--calendar crypto`).
  - Default horizons h = 1, 7, 30.
  - The Log-HAR rolling window is 912 days, matching 630 trading days ≈ 2.5 years for equities.
  - No VIX → stress periods are "days in the top 10% of mean market RV" (ex-post classification, for reporting only).
  - Universe: the top N (=30) assets by 30-day average turnover each day, with at least 250 days of history. Delisted coins are included in the raw data.
- Caveat: listing dates differ by coin, so the panel is unbalanced. Exchange-specific events (maintenance, sharp moves just before delisting) may be mixed in.

**Auxiliary data (equity version)**

- VOLARE (volare.unime.it, after approval): 5-minute RV, RS±, BPV, RQ. Equities from 2015-01-02.
- FRED VIXCLS.
- TFMs: TabPFN-2.5/3.5 (non-commercial, research use allowed), TabICLv2 (permissive).
- Comparisons: per-asset Log-HAR (630-day rolling, daily), pooled HAR, HAR-VIX, market-HAR, pooled LightGBM (fixed/monthly), univariate Chronos-2, TTM.

## 5. Procedure

1. Build the panel, check contiguity (`features.check_contiguous`), create features and targets.
2. Test period: from 2017-07. Report by period: calm / 2018-02 / 2020-03 / 2022 / VIX>30.
3. At each origin t and each h ∈ {1,5,22}: context per layout → one TFM forward pass → quantiles → E[RV].
4. Run the baselines at the same origins with the same information set.
5. Ablations: (N, L), with and without VIX and market features, 10 unseen assets.
6. **Pilot**: h=1, every 5th day, ts/panel/decomp, TabPFN only, per-asset Log-HAR. Scale up if H1 and H3 point the right way.

## 6. Evaluation

- QLIKE = RV/F − log(RV/F) − 1 (main metric); loss ratio against per-asset Log-HAR (ratio of per-asset means, then averaged).
- log-MSE (secondary).
- DM test: per-date mean loss difference, HAC (h−1 lags) + HLN correction. MCS.
- Calibration of predictive distributions: 90% interval coverage.

## 7. Caveats

- Survivorship bias: a balanced panel contains only assets that survived to 2026 — this affects all models equally but should be stated.
- Position-based rolling windows → re-index if an asset has missing stretches.
- VIX (16:15 close) is recorded after RV (16:00 close) but can be used for forecasts of t+1 onwards.
- For h>1 targets overlap, so HAC is required.

## 8. Interpretation map

| Observation | Interpretation |
|---|---|
| panel > ts, xs poor | the cross-sectional direction works, N=40 is small → add assets |
| decomp ≫ panel in stress | extrapolation diagnosis confirmed; justifies splitting roles between TFM and time-series model |
| TFM ≈ daily HAR > fixed LightGBM | the cause of "HARd to Beat" is the re-estimation frequency |
| pooled HAR best | frame the value of TFMs as predictive distributions and no tuning rather than accuracy |
