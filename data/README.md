# data/

`raw/`와 `processed/`의 내용은 git에 올리지 않는다 (`.gitignore`). 원자료 재배포 조건이 불명확하기 때문이다 (VOLARE의 원천은 상용 공급자 Kibot).

## 받아야 할 것

1. **VOLARE** — https://volare.unime.it
   - 미국 주식(stocks), 5분 샘플링 realized measures: RV, 양·음 semivariance, bipower variation, realized quarticity.
   - 기간: 가능한 전체 (주식은 2015-01-02부터).
   - `data/raw/`에 저장 후, 컬럼 이름을 보고 `src/tfm_xs_vol/data.py`의 `VOLARE_COLUMN_MAP`을 채운다.
     표준 이름: `date, asset, rv, rs_neg, rs_pos, bpv, rq`. 여러 파일이면 하나의 tidy 파일로 합쳐 `processed/`에 저장.
   - 이용 조건(인용 요구 등)을 확인해 README에 적어 둔다.

2. **VIX** — https://fred.stlouisfed.org/series/VIXCLS → "Download" → CSV → `data/raw/VIXCLS.csv`
   (또는 실행 시 `--vix-download`로 자동 다운로드)

## 받은 뒤 확인

```python
from tfm_xs_vol.data import load_panel
from tfm_xs_vol.features import add_trading_index, check_contiguous
df = add_trading_index(load_panel("data/processed/panel.parquet"))
print(df.asset.nunique(), df.date.min(), df.date.max())
print(check_contiguous(df).sort_values().tail())   # 결측 구간이 있는 종목
```
