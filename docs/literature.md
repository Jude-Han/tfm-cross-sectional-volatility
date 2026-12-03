# 선행연구 메모

## 패널·pooling 변동성 예측
- Bollerslev, Hood, Huss, Pedersen (2018), *Risk Everywhere: Modeling and Managing Volatility*, RFS 31(7). 50개 이상 상품·4개 자산군, 패널 추정이 표본 외 위험 예측 개선. https://pure.au.dk/ws/files/154593513/Bollerslev_2018_Risk_everywhere_VOR.pdf
- Zhang, Zhang, Cucuringu, Qian (2024), *Volatility Forecasting with Machine Learning and Intraday Commonality*, JFEC 22(2). 자산별 / universal / augmented 비교, unseen 종목에서도 유지. https://arxiv.org/abs/2202.08962
- Market-HAR (시장 실현 (semi)분산을 HAR에 추가, 종목 변동성 예측 9.80%p 개선). https://eprints.lancs.ac.uk/id/eprint/170334/1/SSRN_id3496804.pdf
- Christensen, Siggaard, Veliyev (2023), *A Machine Learning Approach to Volatility Forecasting*, JFEC 21(5). DJIA 구성종목, firm characteristics 포함 ML. https://arxiv.org/abs/2601.13014
- Audrino & Chassot, *HARd to Beat: The Overlooked Impact of Rolling Windows in the Era of ML*. 1,445종목, 매일 재추정 HAR ≥ ML, VIX 추가 효과. https://arxiv.org/abs/2406.08041

## 시계열 FM과 변동성
- *Forecasting Realized Volatility with Time Series Foundation Models* (2026), VOLARE, zero-shot TSFM 9개 vs 계량경제 모형 8개. Chronos-2·TabPFN-TS 미포함. https://arxiv.org/abs/2607.05291
- Goel et al. (2025), TimesFM 실현변동성 — fine-tuning 필요. https://arxiv.org/abs/2505.11163

## 데이터
- Binance 공개 데이터 (주 데이터): https://data.binance.vision · https://github.com/binance/binance-public-data
- VOLARE (허가 대기): Cipollini et al. (2026). https://arxiv.org/abs/2602.19732 · https://volare.unime.it
- FRED VIXCLS: https://fred.stlouisfed.org/series/VIXCLS
- (선택) Optiver Realized Volatility Prediction (Kaggle): 112종목, 10분 구간, time_id 섞임 → 교환 가능 환경.

## TFM
- TabPFN-2.5 report (비상업 라이선스, ~50k행 설계). https://arxiv.org/abs/2511.08667
- TabICLv2 (ICML 2026, 허용적 라이선스). https://arxiv.org/abs/2602.11139 · https://github.com/soda-inria/tabicl

## 관련 프로젝트 문헌 (옵션·IV)
- VolNP: SABR prior 사전학습 neural process로 IV surface 복원. https://arxiv.org/abs/2509.11928
