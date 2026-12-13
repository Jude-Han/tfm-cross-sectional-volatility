# Results (as of 2026-12-09, including the 250-day TabPFN context)

40 stocks (VOLARE 5-minute RV, 2015-01 to 2026-10) + VIX, forecast origins every 5 trading days.
All numbers are **QLIKE loss ratios against per-asset Log-HAR** (below 1 means better than HAR), computed only on the (asset, date) rows that every compared method forecast.
p-values come from Diebold–Mariano tests on the per-date mean loss difference. "Stress" collects only days with VIX>30; there are just 31 (h=1) / 28 (h=5) / 33 (h=22) such days, so treat it as indicative.

Reproduction:
- Forecast runs: `scripts/run_pilot.py`, `scripts/run_lgbm.py`
- Tables: `docs/tables/`
- Figures: `scripts/make_figures.py` → `docs/figures/`
- Paper figures and draft: `scripts/make_paper_figures.py` → `paper/`

---

## 1. One-line summary

> **What decides performance in cross-sectional volatility forecasting is the row layout (decomp: separating the market level from each asset's relative level). Given the same amount of data, TabPFN matches or beats OLS, LightGBM and quantile LightGBM without any training or tuning (for both mean and distributional forecasts). TabPFN also reaches full-history models with short data: 120 days are enough at h=1 and 250 days at h=5 (h=5, L=250: 1.004 vs full-history LightGBM, p=0.42). LightGBM given the same 250 days still trails by 1.6%. In short, the strength of the TFM is "data efficiency".**

What the presentation can and cannot claim (2026-12-09, including L=250):

**Can claim**
- The decomp layout is better than the panel layout, and the gap grows with the horizon (OLS 0.66× at h=22, 40/40 assets).
- **TabPFN ≥ LightGBM on the same data:** 0.988 at h=1 with 120 days (p=0.016), 0.996 at h=5 with 120 days (p=0.62), 0.989 at h=5 with 250 days (p=0.083; 0.989 vs quantile LightGBM, p=0.012).
- **With a longer context TabPFN catches up with full-history models:** at h=5, L=250 is 2.3% better than L=120 (0.977, p<0.001, 39/40 assets, in both halves). It ties full-history LightGBM (1.004, p=0.42). Its distribution (CRPS) also ties full-history quantile LightGBM (1.001, p=0.31).
- With no training or tuning and only a 120-day context, TabPFN matches LightGBM trained on the full history at h=1 (0.999, p=0.80).
- **Predictive distributions:** TabPFN produces distributions that are well calibrated into the tail without training (h=1 99% exceedance 1.5%, target 1%).
  - Clearly better than the "mean + Gaussian" models (2.4–2.6%).
  - Better than quantile LightGBM trained on the same 120 days (CRPS 1.0%, p<0.001).
  - Ties full-history quantile LightGBM at h=1 (1.000, p=0.71).
- The h=1 rerun reproduced the earlier mean forecasts exactly (74,400 rows, maximum relative error 9×10⁻⁷).

**Cannot claim**
- "TFMs beat existing ML (unconditionally)": at best TabPFN ties full-history LightGBM. With a short context (h=5, L=120) it is 2.7% behind.
- "Distributional forecasting is a TFM-only strength": quantile LightGBM with the full history ties TabPFN at h=1. The TFM-specific strength is not the distribution itself but producing it "straight from a short context".
- "The TFM clearly beats the strongest linear model": vs OLS ts 0.981 at h=1 (p=0.044) and 1.011 at h=5 (p=0.51).
- Refit frequency matters (H4): fixed and monthly LightGBM are the same. What matters is the length of history used for training.

---

## 2. What was compared

| Name | Description |
|---|---|
| Per-asset HAR (reference = 1) | Log-HAR per asset, 630-day rolling window, re-estimated at every origin |
| pooled HAR | Log-HAR with all assets in one regression |
| OLS ts | Per-asset regression, features = 3 HAR terms + downside semivariance + VIX. Strongest linear benchmark |
| OLS / TabPFN `panel` | Context = last 120 days × 40 assets; features = asset HAR + market means + VIX |
| OLS / TabPFN `decomp` | Predict the relative level U from the context; market level M from a market HAR (or + VIX: `_mvix`) |
| LightGBM `panel` / `decomp` | Same features and targets, **trained on the whole long history**. Fixed = trained once at the first origin / monthly = expanding-window refit every 22 trading days |
| Quantile LightGBM (`lgbmq`, `lgbmq120`) | Learns 11 quantiles (1–99%) of the decomp U directly. Full history with monthly refits, or last 120 days refit at every origin |

- TabPFN settings: `tabpfn` 10.3.0 with its default regression checkpoint (TabPFN-3.5 according to the package default; an earlier version of this note said v2.5 — confirm from the cached checkpoint name), ensemble of 4, context L=120 days, run at h=1 and 5.
- `lgbm120`: control group in which LightGBM gets only the same last 120 days as TabPFN and is refit at every origin.
- LightGBM settings (our choice, no tuning): learning rate 0.03, 15 leaves, minimum 100 samples per leaf, row and column subsampling 0.8. Early stopping on the last 10% of dates, then a refit on all rows.
- The level forecast is exp(μ + s²/2), where s² is the residual variance on the validation window.

---

## 3. Verdict by hypothesis

### Primary test (pre-specified): TabPFN decomp vs OLS decomp → **supported, but not a TFM-specific effect**

| h=1 comparison | Loss ratio | p | Asset wins | First / second half |
|---|---|---|---|---|
| TabPFN decomp ÷ OLS decomp | 0.988 | <0.001 | 33/40 | 0.992 (p=0.037) / 0.984 (p<0.001) |
| LightGBM decomp ÷ OLS decomp | 0.989 | <0.001 | 30/40 | 0.993 (p=0.040) / 0.985 (p<0.001) |
| **TabPFN decomp ÷ LightGBM decomp** | **0.999** | **0.80** | 18/40 | 1.000 / 0.999 |
| TabPFN decomp+VIX ÷ LightGBM decomp+VIX | 0.998 | 0.53 | 20/40 | |

The two halves are split at 2022-03-16.

**Interpretation:** beating OLS inside decomp is an effect of "nonlinear learners". TabPFN and LightGBM cannot be told apart.

LightGBM also beats OLS at longer horizons.
- h=5: 0.975 (p<0.001, 33/40)
- h=22: 0.979 (p=0.003, 30/40)

### Why TabPFN fell behind at h=5: the amount of training data

At h=5, TabPFN `decomp` is 0.980 against HAR: the same as OLS `decomp` (0.979) and worse than LightGBM (0.954).

To separate the causes, we gave LightGBM **exactly the same information** as TabPFN: only the last 120 days × 40 assets, refit at every origin (`lgbm120`). The results:

| Comparison (decomp) | h=1 | h=5 |
|---|---|---|
| TabPFN ÷ LightGBM (same 120 days) | **0.988** (p=0.016, 25/40) | 0.996 (p=0.62) |
| TabPFN ÷ LightGBM (full history) | 0.999 (p=0.80) | **1.027** (p<0.001, 6/40) |
| LightGBM 120 days ÷ LightGBM full history | 1.011 (p=0.022) | **1.031** (p<0.001, 5/40) |
| TabPFN ÷ OLS (same 120 days) | 0.988 (p<0.001) | 1.002 (p=0.79) |

**Interpretation**
- LightGBM's lead at h=5 is a **difference in the amount of data**, not in the model. LightGBM itself gets 3.1% worse when cut to 120 days, and then ties TabPFN.
- The h=5 target (the mean over the next 5 days) has only 24 non-overlapping windows in 120 days, so a short context carries much less information than at h=1.
- On the same data, TabPFN matches or beats LightGBM. At h=1, TabPFN with only 120 days performs as well as full-history LightGBM. This is the **data efficiency** of the TFM.
- The next experiment is therefore **a longer TabPFN context** (L=250, 500), to check whether the gap at h=5 closes.

### 250-day context (h=5) → **TabPFN catches up with full-history models; LightGBM does not with 250 days**

If the h=5 gap was caused by the amount of data, a longer context should close it. To check this we reran TabPFN with L=250 (250 days × 40 assets ≈ 10,000 rows) (Mac, 463 origins, about 12 hours). The same 250-day controls (OLS, LightGBM mean and quantile versions, refit at every origin) were also produced.

**Mean forecasts (QLIKE), 18,520 rows** (in parentheses: p-value and number of assets where the first model wins)

| Comparison | Loss ratio | Interpretation |
|---|---|---|
| TabPFN 250 ÷ TabPFN 120 | **0.977** (p<0.001, 39/40) | a longer context clearly helps; 0.978 / 0.976 in the two halves |
| TabPFN 250 ÷ LightGBM full history | 1.004 (p=0.42) | **tie**; the h=5 gap (1.027) is gone |
| TabPFN 250 ÷ quantile LightGBM full history | 1.000 (p=0.99) | tie |
| TabPFN 250 ÷ LightGBM 250 days | 0.989 (p=0.083, 26/40) | on the same data TabPFN is better |
| TabPFN 250 ÷ quantile LightGBM 250 days | 0.989 (p=0.012, 29/40) | on the same data TabPFN is better |
| TabPFN 250 ÷ OLS 250 days | 0.982 (p=0.013, 32/40) | |
| LightGBM 250 days ÷ LightGBM full history | 1.016 (p=0.003, 7/40) | 250 days are still not enough for LightGBM |

Against HAR: TabPFN 250 0.958, full-history LightGBM 0.954, full-history quantile LightGBM 0.958, TabPFN 120 0.980.

**Distributional forecasts (CRPS), h=5**

| Method | CRPS ÷ TabPFN 250 | 80% coverage | 99% upper exceedance (target 1%) | 99% exceedance with VIX>30 |
|---|---|---|---|---|
| Quantile LightGBM, full history | 0.999 (p=0.31) | 82.1% | 2.1% | 3.6% |
| **TabPFN 250** | 1 | 80.9% | 2.3% | 3.8% |
| LightGBM mean+Gaussian, full history | 1.002 (p=0.18) | 83.4% | 2.9% | 4.5% |
| Quantile LightGBM, 250 days | 1.007 (p<0.001) | 81.5% | 2.4% | 4.0% |
| TabPFN 120 | 1.009 (p<0.001) | 80.4% | 2.6% | 3.8% |
| LightGBM mean+Gaussian, 250 days | 1.013 (p<0.001) | 82.7% | 3.0% | 4.5% |
| OLS 250 days | 1.018 (p<0.001) | 83.5% | 2.9% | 4.2% |

**Interpretation (Figure 11)**
- At every data length, TabPFN sits below (is better than) the other models of the same length.
- TabPFN already reaches the full-history level at 250 days. LightGBM stays 1.5–1.6% above it at 250 days.
- So TabPFN needs far less data to match a full-history model. This is the **data efficiency** of a pretrained TFM.
- Cost: TabPFN 250 takes about 95 s per origin (MPS, ensemble of 4), about 3× L=120 (32 s). Full-history LightGBM with monthly refits takes under 1 s per origin.

### Predictive distributions → **on the same data TabPFN ≥ quantile LightGBM; most of the advantage over Gaussian baselines is "distribution shape"**

**Method.** Each model's predictive distribution of log volatility Y = M + U is represented in the same way.
- M: the market model's Gaussian distribution (market HAR)
- U: represented by 49 quantile points.
  - TabPFN: its own quantiles
  - LightGBM quantile regression (`lgbmq`): learns 11 levels (1%–99%) directly, interpolated to 49
  - "Mean + Gaussian" models (LightGBM, OLS): points taken from a Gaussian (mean, residual variance)

**Metrics**
- Interval coverage
- Upper exceedance rate: corresponds to a volatility VaR
- CRPS: score of the whole distribution, lower is better
- PIT: the quantile of the realized value within the predictive distribution

**h=1** (18,600 rows, 465 origins)

| Method | 80% coverage | 90% coverage | 99% upper exceedance (target 1%) | 99% exceedance with VIX>30 | CRPS ÷ TabPFN |
|---|---|---|---|---|---|
| **TabPFN (120-day context)** | 80.6% | 90.1% | 1.5% | 3.5% | 1 |
| Quantile LightGBM (full history) | 81.2% | 90.3% | 1.6% | 3.4% | 1.000 (p=0.71) |
| Quantile LightGBM (same 120 days) | 80.7% | 89.8% | 1.9% | 4.1% | **1.010 (p<0.001)** |
| LightGBM mean+Gaussian (full history) | 83.3% | 91.2% | 2.4% | 6.0% | 1.005 (p=0.002) |
| OLS mean+Gaussian (same 120 days) | 83.2% | 91.1% | 2.4% | 6.0% | 1.014 (p<0.001) |
| LightGBM mean+Gaussian (same 120 days) | 83.0% | 90.9% | 2.6% | 8.5% | 1.016 (p<0.001) |

With VIX in the market model, the 99% exceedance rate in the crisis periods is 2.2% for TabPFN and 2.2% for quantile LightGBM (full history).

**h=5** (18,520 rows, 463 origins)

| Method | 80% coverage | 99% upper exceedance | CRPS ÷ TabPFN |
|---|---|---|---|
| Quantile LightGBM (full history) | 82.1% | 2.1% | **0.989 (p<0.001)** |
| LightGBM mean+Gaussian (full history) | 83.4% | 2.9% | 0.993 (p<0.001) |
| **TabPFN (120-day context)** | 80.4% | 2.6% | 1 |
| Quantile LightGBM (same 120 days) | 81.4% | 2.5% | 1.003 (p=0.084) |
| OLS mean+Gaussian (same 120 days) | 83.2% | 2.9% | 1.010 (p<0.001) |
| LightGBM mean+Gaussian (same 120 days) | 82.2% | 3.1% | 1.012 (p<0.001) |

**Interpretation**
1. **TabPFN's advantage over the "mean + Gaussian" baselines comes mainly from distribution shape**, i.e. whether a heavy-tailed, asymmetric distribution can be represented. Quantile LightGBM, which learns the shape directly, gets a similar improvement in tail calibration (99% exceedance at h=1 from 2.4% → 1.6%).
2. **On the same data (120 days), TabPFN ≥ quantile LightGBM.** At h=1 it has a 1.0% CRPS advantage (p<0.001) and a crisis-period 99% exceedance of 3.5% vs 4.1%. At h=5 they tie (p=0.084).
3. **Quantile LightGBM with the full history** ties TabPFN at h=1 and is 1.1% ahead at h=5 — the same pattern as for mean forecasts (QLIKE).
   - Mean forecast of quantile LightGBM: h=1 ÷ TabPFN 1.003 (p=0.40), h=5 0.977 (p<0.001)
4. In short, TabPFN's advantage is that **without training and from a short context alone, it produces a whole distribution at least as good as a dedicated model trained on that same data**. It does not surpass a dedicated model that uses the long history.

Caveat: with a 49-quantile representation the outer 1% tails are cut off, so 98% coverage is understated for every model. All models are represented the same way, so model comparisons are unaffected.

### Secondary test: best TabPFN vs the strongest linear benchmark (OLS ts) → **weak**

| Comparison | h | Loss ratio | p | First / second half |
|---|---|---|---|---|
| TabPFN decomp+VIX ÷ OLS ts | 1 | 0.981 | 0.044 | 0.974 (p=0.076) / 0.989 (p=0.33) |
| LightGBM decomp+VIX ÷ OLS ts | 1 | 0.983 | 0.075 | 0.975 / 0.992 |
| LightGBM decomp+VIX ÷ OLS ts | 5 | 0.992 | 0.59 | |
| LightGBM decomp+VIX ÷ OLS ts | 22 | 0.967 | 0.51 | |

The direction is consistently below 1, but significance is borderline. TabPFN `ts` has not been run yet.

### H1 pooling (`panel` > `ts`) → **rejected**

- OLS panel at h=1 is 0.989, worse than OLS ts (0.970).
- At h=5 it is 1.128 (0/40 assets) and at h=22 1.440 (1/40), much worse even than HAR.
- TabPFN panel (0.995) and LightGBM panel (0.999) gain nothing either.

Simply stacking many assets in one context leaves the learner to deal with the level differences between assets.

### Layout effect (`decomp` > `panel`) → **supported, stronger at longer horizons**

| Comparison | h=1 | h=5 | h=22 |
|---|---|---|---|
| OLS decomp ÷ OLS panel | 0.985 (p=0.31, 29/40) | 0.867 (p=0.008, 40/40) | 0.656 (p=0.001, 40/40) |
| LightGBM decomp ÷ panel (monthly) | 0.964 (p=0.017, 34/40) | 0.922 (p=0.001, 39/40) | 0.813 (p=0.049, 40/40) |
| TabPFN decomp ÷ panel | 0.967 (p=0.099, 35/40) | not run | not run |

At h=1 the decomp gain is concentrated in the first half of the sample. For example, LightGBM is 0.929 in the first half and 1.001 in the second.

### H3 decomp degrades less than panel in stress (VIX>30) → **supported for TabPFN and LightGBM, not for OLS at h=1**

Stress loss ratios at h=1:

| | panel | decomp |
|---|---|---|
| TabPFN | 0.934 | 0.790 (decomp÷panel 0.846) |
| LightGBM | 0.949 | 0.792 (÷panel 0.835) |
| OLS | 0.738 | 0.794 (OLS panel is actually better) |

- At h=22, decomp dominates for OLS too (decomp÷panel 0.394).
- With only about 30 days, look only at the direction.

### H4 re-estimation frequency ("daily-updated TFM ≥ daily HAR > fixed LightGBM") → **rejected**

- Fixed LightGBM decomp beats the daily re-estimated HAR (0.966, p=0.044).
- Fixed LightGBM decomp ties TabPFN (0.996, p=0.44).
- In decomp, monthly refits and a single fit make no difference.
  - h=1: 0.997 (p=0.48)
  - h=5: 0.993
  - h=22: 0.993
- Only in panel are monthly refits slightly better (0.968, p=0.12).

In conclusion, the reason HAR is "hard to beat" is not the re-estimation frequency but whether the layout handles the level-shifting structure (non-stationarity). decomp hands that non-stationarity to the market model, so the relative-level model is fine even with an old training window.

### Adding VIX to the market model (`_mvix`)

| h | Result |
|---|---|
| 1 | about 1% gain on average, not significant (OLS 0.990, p=0.21 / LightGBM 0.991, p=0.28). About 10% gain in stress (0.90) |
| 5 | no gain (LightGBM 1.009, p=0.43) |
| 22 | actually a loss (1.030, p=0.026) |

VIX can be seen as short-horizon, crisis-regime information.

### H2 (row budget), H5 (unseen assets) → **not run**

---

## 4. Table

TabPFN exists only at h=1 and 5; h=22 has only OLS, HAR and LightGBM.
p-values use HAC lags matched to the actual overlap (⌈h/5⌉−1). Values with the original conservative h−1 lags are in `docs/tables/dm_lag_check.csv`. Both give the same conclusions.

| Method | h=1 | h=5 | h=22 |
|---|---|---|---|
| TabPFN decomp+VIX | **0.952** (p=0.013) | 0.988 (p=0.72) | – |
| LightGBM decomp+VIX (monthly) | 0.954 (p=0.016) | 0.963 (p=0.24) | 0.951 (p=0.51) |
| TabPFN decomp | 0.962 (p=0.021) | 0.980 (p=0.47) | – |
| LightGBM decomp (120 days, every origin) | 0.973 (p=0.10) | 0.984 (p=0.53) | – |
| LightGBM decomp (monthly) | 0.963 (p=0.021) | **0.954** (p=0.085) | **0.924** (p=0.30) |
| LightGBM decomp (fixed) | 0.966 (p=0.044) | 0.961 (p=0.17) | 0.931 (p=0.40) |
| OLS decomp+VIX | 0.964 (p=0.055) | 0.985 (p=0.61) | 0.969 (p=0.68) |
| OLS ts | 0.970 (p=0.051) | 0.970 (p=0.19) | 0.984 (p=0.63) |
| OLS decomp | 0.974 (p=0.10) | 0.979 (p=0.39) | 0.944 (p=0.46) |
| pooled HAR | 1.000 | 0.998 | 0.950 (p=0.57) |
| OLS panel | 0.989 | 1.128 (p=0.038) | 1.440 (p=0.001) |
| TabPFN panel | 0.995 | – | – |
| LightGBM panel (monthly) | 0.999 | 1.035 | 1.136 (p=0.008) |

Two things to keep in mind about this table:
- At h=5 and 22 no method is significant against HAR. With about 460 origins and heavy-tailed losses, power is low.
- Learner comparisons within the same layout (Section 3 above) are the more sensitive tests.

Full numbers (asset wins, halves, stress) are in:
- `docs/tables/vs_har_asset.csv`
- `docs/tables/head_to_head.csv`

---

## 5. Figures

- Figures 3, 4: h=1, layout effect and main result (TabPFN, OLS)
- Figures 5, 6: results by VIX regime and cumulative gain
- **Figure 9** (`fig9_horizon_lgbm.png`)
  - (a) Loss ratio by horizon: decomp stays below 1, panel breaks down as h grows.
  - (b) Head-to-head within decomp (h=1 ●, h=5 □): on the same 120 days TabPFN ≥ LightGBM, while full-history LightGBM leads at h=5. This gap equals LightGBM's own 120-day ÷ full-history gap.
- **Figure 11** (`fig11_context_length.png`): h=5 performance by training (context) length (120 days / 250 days / full history)
  - (a) Mean forecasts, relative to full-history LightGBM
  - (b) Distributional forecasts, relative to full-history quantile LightGBM
- **Figure 10** (`fig10_distribution.png`): predictive distributions
  - (a) h=1 upper-tail calibration: TabPFN and quantile LightGBM (full history) are close to the diagonal; mean+Gaussian models have thin tails.
  - (b) 99% exceedance rate, whole period and VIX>30
  - (c) CRPS ÷ TabPFN, h=1 and 5

Print-sized English versions of these figures for the paper are in `paper/figures/` (`scripts/make_paper_figures.py`).

---

## 6. Limitations

1. **Dependence on the sample period.** Most of the gain against HAR comes from 2017-08 to 2022-03 (including COVID). After 2022-03, TabPFN decomp is 0.986 (p=0.50). In contrast, learner comparisons within the same layout (TabPFN/LightGBM > OLS) are significant in both periods.
2. TabPFN was run only with an ensemble of 4 and one seed. Context length was examined only at h=5 with L=120 and 250. h=1 with L=250, and L=500, are not done yet.
3. LightGBM hyperparameters were not tuned. Tuning would likely favour LightGBM.
4. Only 40 large-cap stocks. The crypto results (Figure 8) showed no TabPFN-specific gain, only a pooling gain.
5. Many comparisons were made, so results with p≈0.04–0.1 should be read weakly in light of multiple comparisons. The pre-specified primary test has p<0.001.
6. Stress periods contain only about 30 days.

---

## 7. Suggested next steps (in line with the presentation story)

1. ~~TabPFN decomp h=5~~ (done, 2026-12-08): on the same data TabPFN ≈ LightGBM; behind full-history LightGBM.
2. ~~Longer TabPFN context (h=5, L=250)~~ (done, 2026-12-09): the gap is gone (1.004 vs full-history LightGBM). On the same 250 days TabPFN beats every control.
2-1. (Optional) h=1 with L=250: check whether a longer context lets TabPFN surpass full-history models at h=1 too (Mac, about 12 hours).
3. ~~Rerun TabPFN decomp h=1 with quantiles~~ (done, 2026-12-09): reproducibility confirmed; TabPFN ahead in the distributional evaluation.
3-1. ~~Add a baseline that learns the distribution directly~~ (done, 2026-12-09): added quantile LightGBM. Most of the advantage over Gaussian baselines is due to distribution shape. On the same data TabPFN ≥ quantile LightGBM still holds.
4. TabICL decomp h=1: check whether the result holds for TFMs in general.
5. Lower the priority of TabPFN ts.
6. ~~Paper draft~~ (done, 2026-12-11): ICAIF-style draft in `paper/`.
