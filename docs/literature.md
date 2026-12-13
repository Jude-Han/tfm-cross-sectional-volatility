# Related-work notes

## Panel / pooled volatility forecasting
- Bollerslev, Hood, Huss, Pedersen (2018), *Risk Everywhere: Modeling and Managing Volatility*, RFS 31(7). 50+ instruments across 4 asset classes; panel estimation improves out-of-sample risk forecasts. https://pure.au.dk/ws/files/154593513/Bollerslev_2018_Risk_everywhere_VOR.pdf
- Zhang, Zhang, Cucuringu, Qian (2024), *Volatility Forecasting with Machine Learning and Intraday Commonality*, JFEC 22(2). Compares per-asset / universal / augmented models; results hold on unseen assets. https://arxiv.org/abs/2202.08962
- Market-HAR (adds market realized (semi)variances to HAR; improves individual-stock volatility forecasts by 9.80 pp). https://eprints.lancs.ac.uk/id/eprint/170334/1/SSRN_id3496804.pdf
- Christensen, Siggaard, Veliyev (2023), *A Machine Learning Approach to Volatility Forecasting*, JFEC 21(5). DJIA constituents, ML with firm characteristics. https://arxiv.org/abs/2601.13014
- Audrino & Chassot, *HARd to Beat: The Overlooked Impact of Rolling Windows in the Era of ML*. 1,445 stocks; daily re-estimated HAR ≥ ML; effect of adding VIX. https://arxiv.org/abs/2406.08041

## Time-series foundation models and volatility
- *Forecasting Realized Volatility with Time Series Foundation Models* (2026): VOLARE, 9 zero-shot TSFMs vs 8 econometric models. Does not include Chronos-2 or TabPFN-TS. https://arxiv.org/abs/2607.05291
- Goel et al. (2025), TimesFM for realized volatility — requires fine-tuning. https://arxiv.org/abs/2505.11163

## Data
- Binance public data (main data): https://data.binance.vision · https://github.com/binance/binance-public-data
- VOLARE (access pending at the time): Cipollini et al. (2026). https://arxiv.org/abs/2602.19732 · https://volare.unime.it
- FRED VIXCLS: https://fred.stlouisfed.org/series/VIXCLS
- (Optional) Optiver Realized Volatility Prediction (Kaggle): 112 stocks, 10-minute buckets, shuffled time_id → an exchangeable setting.

## TFMs
- TabPFN-2.5 report (non-commercial licence, designed for ~50k rows). https://arxiv.org/abs/2511.08667
- TabICLv2 (ICML 2026, permissive licence). https://arxiv.org/abs/2602.11139 · https://github.com/soda-inria/tabicl

## Related project literature (options / IV)
- VolNP: neural process pretrained on a SABR prior to reconstruct IV surfaces. https://arxiv.org/abs/2509.11928
