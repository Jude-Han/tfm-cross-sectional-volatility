# 실험 설계: 변동성 단면 정식화와 TFM

## 1. 동기

- 여러 자산을 pooling하면 실현변동성 예측이 좋아진다 (Bollerslev et al., 2018; Zhang et al., 2024). 합쳐서 학습한 모델은 처음 보는 종목에서도 유지된다.
- 시장 변동성은 종목 변동성의 핵심 요인이다 (market-HAR).
- 1,445종목 연구(Audrino & Chassot, "HARd to Beat")에서 HAR은 630일 rolling·매일 재추정, ML은 고정 학습 구간이었고, 제대로 맞춘 HAR이 ML과 같거나 더 좋았다. 재추정 빈도가 낮으면 정확도가 크게 떨어졌다.
- **TFM은 학습이 없으므로 매일 context만 바꾸면 곧 매일 재추정이다.** 이 제약이 TFM에는 처음부터 없다.
- TFM은 행이 교환 가능(exchangeable)할 때 잘 맞고, context target 범위 밖 외삽에 약하다 → 행을 시간 축보다 종목 축으로 놓는 편이 사전학습 가정에 가깝다.
- 조사 범위에서 TFM을 패널 변동성 예측에 적용한 연구는 찾지 못했다.

## 2. 정식화

종목 i, 날짜 t, horizon h:

- target  `y_{i,t}^{(h)} = log( (1/h) Σ_{k=1..h} RV_{i,t+k} )`
- feature `x_{i,t} = (log RV_d, log RV_w, log RV_m, log RS⁻, log VIX², m_d, m_w, m_m)`
- 분해    `y = M + U`, `M_t^{(h)} = mean_j y_{j,t}^{(h)}`, `U = y − M`
- **누출 규칙**: 행 (j,s)는 `tidx(s) + h ≤ t`일 때만 context 사용 가능.

| 배치 | context | 행 수 |
|---|---|---|
| ts | 같은 종목, t−h−W < s ≤ t−h | W |
| xs | 전 종목, s = t−h | N |
| panel | 전 종목, t−h−L < s ≤ t−h | N·L |
| decomp | panel 행, target U, 단면 demean feature. M은 시장 HAR(또는 Chronos-2) | N·L |

**decomp의 이유.** 위기일에는 query feature가 모두 context 범위 밖으로 뛴다(외삽). 시장 수준 M은 1차원 시계열 모델에 맡기고, TFM은 분포가 안정적인 상대 수준 U만 배운다.

**분산 예측으로 변환.** TFM은 log target의 분위수를 준다. `E[RV] = E[exp Y] ≈ mean_k exp(Q(q_k))`, q_k = (k−½)/K. decomp에서는 `exp(M̂ + s²_M/2) · E[exp U]` (M과 U 독립 가정).

## 3. 가설

- H1 pooling: panel > ts
- H2 행 예산: N·L 고정(예: 10×1000, 20×500, 40×250)에서 종목을 늘리는 쪽이 유리
- H3 스트레스: VIX>30 구간에서 decomp가 panel보다 덜 망가짐 (외삽 진단의 증거)
- H4 재추정: 매일 context 갱신 TFM ≥ 매일 재추정 HAR > 고정 구간 LightGBM
- H5 보편성: context에서 뺀 종목을 query로 넣어도 성능 유지

## 4. 데이터·모델

**주 데이터: Binance 현물 5분봉 → 일별 5분 RV** (VOLARE는 접근 허가 대기 중이라 대체).

- 진짜 RV(대리값 잡음 논란 없음), 공개·인증 불필요, 2018년 이후, 수십 개 종목.
- BTC 중심의 강한 공통 요인 → M/U 분해 효과를 보기 좋은 환경.
- 스트레스 구간이 여럿: 2020-03, 2021-05, 2022-05(LUNA), 2022-11(FTX).
- 주식 대비 바뀌는 점:
  - 24시간·365일 → UTC 일 단위, overnight 없음, HAR 창 (7, 30)일 (`--calendar crypto`).
  - 기본 horizon은 h = 1, 7, 30.
  - Log-HAR rolling 창은 주식 630거래일 ≈ 2.5년에 맞춰 912일.
  - VIX 없음 → 스트레스 구간은 "시장 평균 RV 상위 10% 날"(사후 분류, 보고용).
  - 유니버스: 매일 30일 평균 거래대금 상위 N(=30)개, 최소 250일 이력. 상장 폐지 코인도 원자료에 포함.
- 주의: 코인별 상장일이 달라 불균형 패널. 거래소 고유 사건(점검, 상장 폐지 직전 급변)이 섞일 수 있음.

**보조 데이터 (주식 버전)**

- VOLARE (volare.unime.it, 허가 후): 5분 RV, RS±, BPV, RQ. 주식은 2015-01-02부터.
- FRED VIXCLS.
- TFM: TabPFN-2.5/3.5 (비상업, 연구 가능), TabICLv2 (허용적).
- 비교: 종목별 Log-HAR(630일 rolling, 매일), pooled HAR, HAR-VIX, market-HAR, pooled LightGBM(고정/월별), Chronos-2 단변량, TTM.

## 5. 절차

1. 패널 구축, contiguity 확인(`features.check_contiguous`), feature·target 생성.
2. test: 2017-07 이후. 구간별 보고: 평시 / 2018-02 / 2020-03 / 2022 / VIX>30.
3. 매 origin t, 각 h ∈ {1,5,22}: 배치별 context → TFM forward 1회 → 분위수 → E[RV].
4. 기준 모형을 같은 origin·같은 정보 집합으로 실행.
5. Ablation: (N, L), VIX·시장 feature 유무, unseen 종목 10개.
6. **파일럿**: h=1, 5일 간격, ts/panel/decomp, TabPFN 하나, 종목별 Log-HAR. H1·H3 방향이 보이면 전체로 확장.

## 6. 평가

- QLIKE = RV/F − log(RV/F) − 1 (주 지표), 종목별 Log-HAR 대비 손실비 (종목별 평균의 비율을 다시 평균).
- log-MSE (보조).
- DM 검정: 날짜별 평균 손실 차이, HAC(h−1 lag) + HLN 보정. MCS.
- 예측분포 보정: 90% 구간 coverage.

## 7. 주의

- 생존 편향: balanced panel은 2026년까지 살아남은 종목뿐 — 모든 모델에 동일하게 작용하지만 명시.
- 위치 기반 rolling window → 종목별 결측 구간이 있으면 재색인 필요.
- VIX(16:15 종가)는 RV(16:00 종가) 이후이지만 t+1 이후 예측에는 사용 가능.
- h>1은 target이 겹치므로 HAC 필수.

## 8. 결과 해석 지도

| 관찰 | 해석 |
|---|---|
| panel > ts, xs는 나쁨 | 단면 방향은 유효, N=40은 작음 → 종목 확장 |
| 스트레스에서 decomp ≫ panel | 외삽 진단 확인, TFM+시계열 모델 역할 분담 정당화 |
| TFM ≈ 매일 HAR > 고정 LightGBM | "HARd to Beat"의 원인 = 재추정 주기 |
| pooled HAR 최고 | TFM의 가치는 정확도보다 예측분포·튜닝 불필요 쪽으로 정리 |
