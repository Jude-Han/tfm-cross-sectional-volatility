# data/

`raw/`와 `processed/`의 내용은 git에 올리지 않는다 (`.gitignore`). 용량이 크고, 원자료는 언제든 다시 받을 수 있기 때문이다.

## 1. Binance 현물 5분봉 (주 데이터)

출처: https://data.binance.vision (Binance 공개 데이터, 계정 불필요, 저장소 MIT 라이선스).
현물 캔들 월별 파일은 2017-08부터 있다. 파일 경로 형식:
`data/spot/monthly/klines/<SYMBOL>/5m/<SYMBOL>-5m-<YYYY-MM>.zip` (+ `.CHECKSUM`)

```bash
python scripts/download_binance.py                  # 기본 목록 약 70개 USDT 페어, 2018-01 ~ 지난달
python scripts/build_binance_panel.py               # → data/processed/binance_panel.parquet
```

- 다운로드 스크립트는 SHA-256 체크섬을 검증하고, 이미 받은 파일은 건너뛴다 (중단 후 재실행 가능).
- 상장 전·상장 폐지 후의 달은 404라 자동으로 건너뛴다.
- 기본 목록에는 상장 폐지·이름 변경된 코인(LUNA, FTT, MATIC→POL, FTM 등)도 넣었다. 생존 편향을 줄이기 위해서다. 실제 연구 유니버스는 이 목록이 아니라 **매일 그 시점까지의 30일 평균 거래대금 상위 N개**로 정한다 (`features.universe_mask`, 미래 정보 사용 없음).
- 예상 크기: 5분봉 기준 종목·월당 수백 KB, 전체 1~2GB 안팎 (실제 크기는 받으면서 확인).
- 2025-01부터 현물 타임스탬프가 밀리초 → 마이크로초로 바뀐다. 변환기가 자동 처리한다.

변환 정의 (UTC 하루, 5분 로그수익률 r_k, 전날 마지막 봉과 이어서 계산):
`rv = Σ r_k²`, `rs_neg = Σ r_k² 1{r_k<0}`, `rs_pos`, `bpv = (π/2) Σ |r_k||r_{k−1}|`, `rq = (n/3) Σ r_k⁴`, `n_bars`, `quote_volume`(USDT).
분봉이 90% 미만인 날은 제외한다 (`--min-coverage`).

## 2. VIX (주식 버전에서 사용)

https://fred.stlouisfed.org/series/VIXCLS → Download → CSV → `data/raw/VIXCLS.csv`
(또는 실행 시 `--vix-download`). 암호화폐 실험에서는 쓰지 않는다.

## 3. VOLARE 미국 주식 (보조 데이터, 주식 + VIX 버전)

https://volare.unime.it → Realized Variance → Stocks. 받은 폴더(`realized_variance_stocks_YYYYMMDD/`)를 그대로 `data/raw/`에 둔다.
현재 받은 것: 40종목(다우·S&P100 대형주), 2015-01-02 ~ 2026-10-30, 2,975거래일, 결측 없음.

```bash
python scripts/build_volare_panel.py                    # rv5 → data/processed/volare_stocks_panel.parquet
python scripts/build_volare_panel.py --measure rv5_ss   # 견고성: 5분 subsampled RV (또는 rk)
```

매핑: `symbol→asset, rv5→rv, rsn5→rs_neg, rsp5→rs_pos, bv5→bpv, rq5→rq`, `quote_volume = volume × close_price`.
인용: Cipollini et al. (2026), VOLARE, doi:10.48550/arXiv.2602.19732.

## 4. 종목 분할 규칙 (Binance)

7일을 넘는 공백이 있으면 그 뒤를 별도 종목(`~2`)으로 나눈다 (`--max-gap-days`).
같은 티커가 다른 코인으로 재사용되거나(LUNAUSDT: 2022-05 붕괴 후 재출시된 새 체인) 장기 거래정지(FTTUSDT 313일)된 경우를 분리하기 위해서다.
현재 데이터에서는 `LUNAUSDT~2`, `FTTUSDT~2`, `ALGOUSDT~2`가 생긴다.

## 받은 뒤 확인

```python
import pandas as pd
p = pd.read_parquet("data/processed/binance_panel.parquet")
print(p.asset.nunique(), p.date.min(), p.date.max())
print(p.groupby("asset").date.agg(["min", "max", "size"]).sort_values("min"))
```
