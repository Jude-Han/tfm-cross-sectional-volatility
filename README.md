# tfm-xs-vol — Tabular Foundation Model로 하는 변동성 단면(패널) 예측

**연구 질문.** 같은 TFM 가중치를 쓰되, 실현변동성 예측 문제를 *어떤 행들로* context를 구성하느냐(시계열 / 단면 / 패널 / 시장·상대 분해)에 따라 성능이 어떻게 달라지는가? 학습 없이 매일 context만 갈아 끼우는 TFM이 "매일 재추정한 HAR이 ML을 이긴다"는 결과(HARd to Beat)를 뒤집을 수 있는가?

**데이터.** (1) Binance 현물 5분봉(data.binance.vision)으로 만든 일별 5분 RV 패널 — 73개 코인(분할 포함), 2018-01 ~ 2026-10, UTC 일 단위, HAR 창 7·30일. (2) VOLARE 미국 주식 40종목 5분 RV, 2015-01 ~ 2026-10, + FRED VIX.

자세한 설계: [`docs/experiment_design.md`](docs/experiment_design.md) · 선행연구: [`docs/literature.md`](docs/literature.md) · 데이터: [`data/README.md`](data/README.md)

## 네 가지 행 배치 (row layouts)

예측 시점 t, horizon h에서 행 (j, s)는 **tidx(s) + h ≤ t** 일 때만 context에 들어갈 수 있다 (target이 이미 관측됨).

| 배치 | context 행 | 직관 |
|---|---|---|
| `ts` | 종목 i의 최근 W일 | 한 종목의 과거만 본다 |
| `xs` | 직전 확정일(t−h)의 전 종목 | 같은 날을 겪은 종목들 |
| `panel` | 최근 L일 × 전 종목 | 위 둘의 결합 |
| `decomp` | panel과 같은 행, target = 종목 간 상대 수준 U | 시장 수준 M은 시계열 모델, 상대 수준 U는 TFM |

`y = log(평균 RV_{t+1..t+h})`, `y = M + U` (M: 단면 평균, U: 종목 간 상대 수준)으로 정확히 분해된다.

## 구조

```
tfm-xs-vol/
├── src/tfm_xs_vol/
│   ├── binance.py     # kline zip → 일별 RV, RS±, BPV, RQ, 거래대금 (ms/µs 타임스탬프 처리)
│   ├── data.py        # 패널·FRED VIX 로딩
│   ├── features.py    # HAR feature, h-step target, 유동성 유니버스, M/U 분해
│   ├── contexts.py    # 누출 없는 context 구성 (ts/xs/panel/decomp)
│   ├── baselines.py   # Log-HAR (종목별·pooled, 매일 재추정), 시장 수준 모델
│   ├── tfm.py         # TabPFN/TabICL 분위수 어댑터, E[exp(Y)] 계산
│   ├── metrics.py     # QLIKE, Diebold–Mariano(HAC + HLN)
│   └── synthetic.py   # 테스트용 합성 패널
├── scripts/
│   ├── download_binance.py     # 원자료 다운로드 (표준 라이브러리만 사용)
│   ├── build_binance_panel.py  # zip → data/processed/binance_panel.parquet
│   └── run_pilot.py            # 파일럿 실험
├── tests/                 # 누출·분해·유니버스·Binance 변환 단위 테스트
├── docs/
├── data/                  # raw/, processed/ — git에 올리지 않음
├── notebooks/
└── results/               # 실험 산출물 — git에 올리지 않음
```

## 설치

```bash
python3 -m venv .venv && source .venv/bin/activate
which python                           # …/tfm-xs-vol/.venv/bin/python 이어야 함
python -m pip install -e ".[dev]"     # 핵심 + 테스트
python -m pip install -e ".[tfm]"     # TabPFN, TabICL (PyTorch 포함, 용량 큼)
python -m pip install -e ".[ts,gbm]"  # 선택: Chronos-2, LightGBM
python -m pytest                       # 20개 테스트 통과해야 함
```

`pytest`/`pip`를 그냥 쓰면 venv 밖(예: Homebrew Python)의 것이 실행될 수 있다. 항상 `python -m ...` 형태로 실행한다.

TabPFN-2.5 이후 가중치는 Hugging Face **gated** 모델이다. https://huggingface.co/Prior-Labs/tabpfn_3_5 에서 약관 동의 후 `hf auth login` 필요. (비상업 라이선스 — 연구 용도는 가능.) TabICLv2는 허용적 라이선스로 자동 다운로드된다.

## 실행

```bash
# 0) 파이프라인 점검 (합성 데이터, TFM 불필요, 약 10초)
python scripts/run_pilot.py --synthetic --models ols --modes ts,xs,panel,decomp

# 1) 원자료 다운로드 (본인 컴퓨터에서; 재실행하면 이어받기)
python scripts/download_binance.py

# 2) 일별 RV 패널 생성
python scripts/build_binance_panel.py

# 3) 파일럿: 유동성 상위 30종목, h=1, 5일 간격, TabPFN
python scripts/run_pilot.py --panel data/processed/binance_panel.parquet --calendar crypto \
    --universe-top 30 --har-window 912 --models tabpfn --modes ts,panel,decomp --h 1 --step 5

# 주식 버전 (VOLARE + VIX). decomp의 시장 수준 모델: har(기본) / har-vix — 둘 다 주면 U는 한 번만 예측
python scripts/build_volare_panel.py
python scripts/run_pilot.py --panel data/processed/volare_stocks_panel.parquet --vix data/raw/VIXCLS.csv \
    --calendar equity --models tabpfn --modes ts,panel,decomp --market-model har,har-vix --h 1 --step 5
```

`decomp` 결과는 시장 모델별로 `<model>_decomp`(시장 HAR), `<model>_decomp_mvix`(시장 HAR-VIX)로 저장된다.

출력: `results/pilot/forecasts_h{h}.csv`, `summary_h{h}.csv` — QLIKE, 종목별 Log-HAR 대비 손실비, DM 검정, 스트레스 구간(시장 RV 상위 10% 날, VIX가 있으면 VIX>30) 손실비.

## 상태

- [x] 핵심 모듈, 누출·유니버스 테스트, 합성 데이터 파일럿
- [x] Binance 다운로드·변환기 (가짜 zip으로 ms/µs·헤더·결측 분봉 처리 검증)
- [x] 실제 Binance 원자료 다운로드 → 패널 생성 (73개, 공백 분할 적용)
- [x] VOLARE 주식 40종목 패널 생성
- [x] 실데이터 기준선: HAR + OLS 대체 모델 (`results/baselines_ols/`)
- [x] TabPFN 어댑터를 실제 가중치로 확인 (TabPFN v2.5, MPS)
- [x] 주식 + VIX: TabPFN panel·decomp, h=1, 5일 간격 (`results/tabpfn_volare_s5*`)
- [x] OLS·HAR h=5·22 (`results/ols_volare_s5_L120_h{5,22}/`)
- [x] LightGBM 기준선 (고정·월별 재학습), h=1·5·22 (`scripts/run_lgbm.py`, `results/lgbm_volare_s5_h*/`)
- [x] 결과 정리: [`docs/results.md`](docs/results.md), 표 `docs/tables/`, 그림 9
- [ ] TabPFN decomp h=5, TabPFN ts, TabICL
- [ ] N×L ablation (H2), unseen 종목 (H5), Chronos-2 시장 모델

LightGBM 기준선 (주식, h=1, 2코어에서 약 10분):

```bash
python scripts/run_lgbm.py --panel data/processed/volare_stocks_panel.parquet --vix data/raw/VIXCLS.csv \
    --calendar equity --h 1 --step 5 --refit fixed,monthly --targets panel,decomp \
    --market-model har,har-vix --out results/lgbm_volare_s5_h1
```
