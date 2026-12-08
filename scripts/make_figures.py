#!/usr/bin/env python
"""Figures for the experiments so far -> docs/figures/*.png

    python scripts/make_figures.py            # run from the repo root

Inputs (all produced earlier in the repo):
    data/processed/volare_stocks_panel.parquet, data/processed/binance_panel.parquet, data/raw/VIXCLS.csv
    results/tabpfn_volare_s5/, results/tabpfn_volare_s5_panel/, results/ols_volare_s5_L120/  (equity, every 5th day)
    results/tabpfn_check/, results/baselines_ols/forecasts_h1_binance.csv        (crypto, every 20th day)
    results/lgbm_volare_s5_h{1,5,22}/, results/ols_volare_s5_L120_h{5,22}/      (fig 9; skipped if absent)

All ratios are pooled QLIKE ratios vs per-asset HAR on the common (asset, date) set.
95% intervals come from the per-date mean loss difference (same construction as the DM test, h=1).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy import stats

# --- palette (validated: blue / orange / aqua; gray = neutral reference) -------------
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8c8c8c"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {"har": GRAY, "ols": BLUE, "tabpfn": ORANGE}
LABEL = {
    "har_asset": "종목별 HAR", "har_pooled": "pooled HAR",
    "ols_ts": "OLS ts (HAR+하락분산+VIX)", "ols_panel": "OLS panel", "ols_decomp": "OLS decomp",
    "ols_decomp_mvix": "OLS decomp + VIX", "tabpfn_panel": "TabPFN panel",
    "tabpfn_decomp": "TabPFN decomp", "tabpfn_decomp_mvix": "TabPFN decomp + VIX",
}


def family(m: str) -> str:
    return "har" if m.startswith("har") else ("ols" if m.startswith("ols") else "tabpfn")


def setup_fonts() -> None:
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["Apple SD Gothic Neo", "AppleGothic", "Noto Sans CJK KR", "Noto Sans CJK JP",
                 "NanumGothic", "Malgun Gothic"]:
        if name in have:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams.update({
        "axes.unicode_minus": False, "figure.dpi": 100, "savefig.dpi": 200,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlecolor": INK, "font.size": 10.5, "legend.frameon": False,
    })


def ygrid(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def xgrid(ax):
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def wide(*frames: pd.DataFrame) -> pd.DataFrame:
    f = pd.concat(frames, ignore_index=True)
    return f.pivot_table(index=["asset", "tidx"], columns="method", values="qlike")


def ratio_ci(w: pd.DataFrame, m: str, base: str = "har_asset") -> tuple[float, float, float, float]:
    """Pooled loss ratio, 95% CI, two-sided p (per-date differences)."""
    d = (w[m] - w[base]).groupby(level="tidx").mean()
    n, mb = len(d), w[base].mean()
    se = d.std(ddof=1) / np.sqrt(n)
    r = w[m].mean() / mb
    p = 2 * stats.t.sf(abs(d.mean() / se), n - 1)
    return r, 1 + (d.mean() - 1.96 * se) / mb, 1 + (d.mean() + 1.96 * se) / mb, p


def pstar(p: float) -> str:
    return "p<0.001" if p < 0.001 else f"p={p:.3f}"


def save(fig, out: Path, name: str) -> None:
    fig.savefig(out / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  ", out / name)


# --- figures ----------------------------------------------------------------------------
def fig0_layouts(out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.6))
    spec = [("ts — 한 종목의 과거만", "ts"), ("xs — 직전 하루의 전 종목", "xs"),
            ("panel — 최근 며칠 × 전 종목", "panel"), ("decomp — panel과 같은 칸, 목표는 U", "decomp")]
    for ax, (title, mode) in zip(axes.ravel(), spec):
        for r in range(5):
            for c in range(7):
                ctx = (r == 0 and c <= 5) if mode == "ts" else (c == 5 if mode == "xs" else 2 <= c <= 5)
                q = (r == 0 and c == 6) if mode == "ts" else c == 6
                fc = AQUA if ctx else (ORANGE if q else "white")
                ax.add_patch(plt.Rectangle((c, 4 - r), 0.86, 0.8, facecolor=fc, edgecolor="#cfcfcf", linewidth=0.8))
            ax.text(-0.35, 4 - r + 0.4, "ABCDE"[r], ha="center", va="center", color=INK2)
        ax.text(5.43, -0.45, "t−1", ha="center", color=INK2, fontsize=9.5)
        ax.text(6.43, -0.45, "t", ha="center", color=INK2, fontsize=9.5)
        ax.text(2.4, -0.45, "← 과거", ha="center", color=INK2, fontsize=9.5)
        ax.set_xlim(-0.8, 7.2)
        ax.set_ylim(-0.8, 5.1)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=11.5)
    h = [plt.Rectangle((0, 0), 1, 1, facecolor=AQUA), plt.Rectangle((0, 0), 1, 1, facecolor=ORANGE)]
    fig.legend(h, ["context (답이 확정된 예제)", "query (오늘 예측할 칸)"], loc="lower center", ncol=2)
    fig.suptitle("그림 0. 네 가지 행 배치 — 종목(A–E) × 날짜 격자에서 모델에게 보여주는 칸", x=0.02, ha="left",
                 fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    save(fig, out, "fig0_layouts.png")


def fig1_data(out: Path, eq: pd.DataFrame, cr: pd.DataFrame, vix: pd.Series) -> None:
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6.4))
    m = eq.groupby("date")["rv"].mean()
    vol = np.sqrt(m * 252) * 100
    a1.plot(vol.index, vol.rolling(20).mean(), color=BLUE, linewidth=1.6, label="40종목 평균 실현변동성 (5분 RV, 20일 평균)")
    v = vix.loc[vol.index.min():vol.index.max()]
    a1.plot(v.index, v.rolling(20).mean(), color=GRAY, linewidth=1.2, label="VIX (20일 평균)")
    a1.set_ylabel("연율 변동성 (%)")
    a1.set_title("(a) 미국 주식 (VOLARE 40종목) — 변동성은 몰려서 오르고 천천히 식는다")
    a1.legend(loc="upper left")
    ygrid(a1)
    c = cr.groupby("date")["rv"].median()
    cv = np.sqrt(c * 365) * 100
    a2.plot(cv.index, cv.rolling(20).mean(), color=ORANGE, linewidth=1.6, label="코인 중앙값 실현변동성 (20일 평균)")
    top = cv.rolling(20).mean().max() * 1.12
    for d, txt in [("2020-03-12", "COVID"), ("2021-05-19", "2021-05 폭락"), ("2022-05-12", "LUNA"),
                   ("2022-11-09", "FTX"), ("2025-10-10", "2025-10-10")]:
        x = pd.Timestamp(d)
        a2.axvline(x, color="#bdbdbd", linewidth=0.8, linestyle=":", zorder=0)
        a2.text(x, top, txt, ha="center", va="bottom", fontsize=9, color=INK2)
    a2.set_ylim(0, top * 1.12)
    a2.set_ylabel("연율 변동성 (%)")
    a2.set_title("(b) 암호화폐 (Binance 5분봉) — 주식보다 수준이 3~4배 높고 사건마다 급등")
    a2.legend(loc="upper right", bbox_to_anchor=(1, 0.9))
    ygrid(a2)
    fig.suptitle("그림 1. 데이터 개요", x=0.02, ha="left", fontsize=14, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, out, "fig1_data_overview.png")


def fig2_decomp(out: Path, eq: pd.DataFrame) -> None:
    d = eq.copy()
    d["lrv"] = np.log(d["rv"])
    d["m"] = d.groupby("date")["lrv"].transform("mean")
    d["u"] = d["lrv"] - d["m"]
    d = d.loc[(d["date"] >= "2020-01-02") & (d["date"] <= "2020-06-30")]
    show = ["GE", "NVDA", "XOM", "MSFT", "VZ"]  # spread across relative levels so labels do not collide
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6.6), sharex=True)
    for s in show:
        g = d.loc[d["asset"] == s].set_index("date")
        a1.plot(g.index, g["lrv"].rolling(5).mean(), color="#b5b5b5", linewidth=1)
        a2.plot(g.index, g["u"].rolling(5).mean(), color="#b5b5b5", linewidth=1)
        a2.text(g.index[-1] + pd.Timedelta(days=2), g["u"].mean(), s, fontsize=8.5, color=INK2, va="center")
    mm = d.groupby("date")["m"].first()
    a1.plot(mm.index, mm.rolling(5).mean(), color=BLUE, linewidth=2.2, label="M: 그날 40종목 평균 (시장 수준)")
    a1.set_ylabel("log RV")
    span = mm.max() - mm.min()
    a1.set_title(f"(a) 종목 5개의 log RV (회색)와 시장 수준 M (파랑) — 3월에 모두 함께 급등, M은 {span:.1f}만큼 이동")
    a1.legend(loc="upper left")
    ygrid(a1)
    a2.axhline(0, color=BLUE, linewidth=1.2)
    a2.set_ylabel("U = log RV − M")
    a2.set_title("(b) 같은 종목들의 상대 수준 U — 대체로 자기 자리(±0.5) 근처에 머문다")
    ygrid(a2)
    half = (a1.get_ylim()[1] - a1.get_ylim()[0]) / 2
    a2.set_ylim(-half, half)  # same span as panel (a), so the two can be compared by eye
    fig.suptitle("그림 2. 왜 분해(decomp)하는가 — 2020년 상반기 COVID 충격 (5일 이동평균, 위아래 같은 눈금 폭)", x=0.02, ha="left",
                 fontsize=14, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 0.97, 0.96))
    save(fig, out, "fig2_decomposition_intuition.png")


def bars_from_one(ax, xs, vals, colors, width, hatches=None, note_y=None):
    """Vertical bars that start at the reference 1 (= per-asset HAR); label at the bar end."""
    for i, (x, v, c) in enumerate(zip(xs, vals, colors)):
        if np.isnan(v):
            ax.text(x, note_y if note_y is not None else 1.0, "미실행", ha="center", va="center",
                    fontsize=8.5, color=INK2)
            continue
        ax.bar(x, v - 1, width, bottom=1, color=c, edgecolor="white", linewidth=2,
               hatch=(hatches[i] if hatches else None))
        off = 0.003
        ax.text(x, v - off if v < 1 else v + off, f"{v:.3f}", ha="center", va="top" if v < 1 else "bottom",
                fontsize=8.5, color=INK)


def bars_with_labels(ax, xs, vals, colors, width, hatches=None, fmt="{:.3f}", ci=None):
    for i, (x, v, c) in enumerate(zip(xs, vals, colors)):
        if np.isnan(v):
            ax.text(x, 1.0, "미실행", ha="center", va="bottom", fontsize=8.5, color=INK2)
            continue
        ax.bar(x, v, width, color=c, edgecolor="white", linewidth=2,
               hatch=(hatches[i] if hatches else None))
        top = v if ci is None else ci[i][1]
        ax.text(x, top + 0.006, fmt.format(v), ha="center", va="bottom", fontsize=8.5, color=INK)
        if ci is not None:
            ax.plot([x, x], ci[i], color=INK, linewidth=1)


def fig3_layouts(out: Path, w: pd.DataFrame, t: pd.DataFrame) -> None:
    """Row layouts at every 5th day: overall and in the stress slice (VIX>30)."""
    vl = vix_of(t)
    tid = w.index.get_level_values("tidx")
    stress = (vl.reindex(tid) > 30).to_numpy()
    n_s = int(pd.Series(tid[stress]).nunique())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, mask, title, ylim in [
            (axes[0], np.ones(len(w), bool), f"(a) 전체 — 예측 시점 {w.index.get_level_values(1).nunique()}개", (0.94, 1.04)),
            (axes[1], stress, f"(b) 위기 구간 VIX>30 — 예측 시점 {n_s}개", (0.62, 1.05))]:
        s = w.loc[mask]
        base = s["har_asset"].mean()
        for k, lay in enumerate(["ts", "panel", "decomp"]):
            for j, fam in enumerate(["ols", "tabpfn"]):
                m = f"{fam}_{lay}"
                v = s[m].mean() / base if m in s else np.nan
                bars_from_one(ax, [k + (j - 0.5) * 0.36], [v], [COLOR[fam]], 0.34,
                              note_y=ylim[0] + 0.25 * (1 - ylim[0]))
        ax.axhline(1, color=INK2, linewidth=1)
        ax.set_xticks(range(3), ["ts", "panel", "decomp"])
        ax.set_ylim(*ylim)
        ax.set_title(title)
        ygrid(ax)
    axes[0].set_ylabel("QLIKE 비율 (기준선 1 = 종목별 HAR, 아래로 갈수록 좋음)")
    h = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)]
    fig.legend(h, ["OLS (선형 대조군)", "TabPFN"], loc="upper left", ncol=2, bbox_to_anchor=(0.01, 0.9))
    fig.suptitle("그림 3. 행 배치 효과 — 미국 주식, 5일 간격 (TabPFN ts는 미실행)",
                 x=0.02, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    save(fig, out, "fig3_layout_effect.png")


def load_main(root: Path) -> pd.DataFrame:
    t = pd.read_csv(root / "results/tabpfn_volare_s5/forecasts_h1.csv")
    tp = pd.read_csv(root / "results/tabpfn_volare_s5_panel/forecasts_h1.csv")
    tp = tp.loc[tp["method"].str.startswith("tabpfn")]
    o = pd.read_csv(root / "results/ols_volare_s5_L120/forecasts_h1.csv")
    o = o.loc[o["method"].str.startswith("ols")]
    return wide(t, tp, o).dropna(), t


def fig4_main(out: Path, w: pd.DataFrame) -> None:
    methods = ["har_pooled", "ols_ts", "ols_decomp", "ols_decomp_mvix", "tabpfn_panel", "tabpfn_decomp",
               "tabpfn_decomp_mvix"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [2.0, 1.15]})
    for i, m in enumerate(methods):
        r, lo, hi, p = ratio_ci(w, m)
        a1.barh(i, r - 1, 0.6, left=1, color=COLOR[family(m)], edgecolor="white", linewidth=2,
                hatch="///" if m.endswith("mvix") else None)
        a1.plot([lo, hi], [i, i], color=INK, linewidth=1.2)
        a1.text(max(hi, 1) + 0.002, i, f"{r:.3f}  ({pstar(p)})", va="center", fontsize=9, color=INK)
    a1.axvline(1, color=INK2, linewidth=1)
    a1.set_yticks(range(len(methods)), [LABEL[m] for m in methods])
    a1.set_xlim(0.9, 1.045)
    a1.invert_yaxis()
    a1.set_xlabel("종목별 HAR 대비 QLIKE 비율 (기준선 1에서 왼쪽으로 갈수록 좋음), 검은 선 = 95% 구간")
    a1.set_title("(a) 전체 성적 — 예측 시점 465개 × 40종목")
    xgrid(a1)
    pairs = [("tabpfn_panel", "ols_panel", "panel"), ("tabpfn_decomp", "ols_decomp", "decomp"),
             ("tabpfn_decomp_mvix", "ols_decomp_mvix", "decomp + VIX"),
             ("tabpfn_decomp_mvix", "ols_ts", "decomp+VIX ÷\nOLS ts")]
    for i, (x, y, lab) in enumerate(pairs):
        r, lo, hi, p = ratio_ci(w, x, base=y)
        a2.barh(i, r - 1, 0.6, left=1, color=ORANGE, edgecolor="white", linewidth=2,
                hatch="///" if "mvix" in x else None)
        a2.plot([lo, hi], [i, i], color=INK, linewidth=1.2)
        a2.text(max(hi, 1) + 0.0015, i, f"{r:.3f}\n({pstar(p)})", va="center", ha="left", fontsize=8.5, color=INK)
    a2.axvline(1, color=BLUE, linewidth=1.2)
    a2.set_yticks(range(len(pairs)), [p[2] for p in pairs])
    a2.set_xlim(0.955, 1.06)
    a2.invert_yaxis()
    a2.set_xlabel("TabPFN ÷ OLS (기준선 1 = OLS, 왼쪽일수록 TabPFN 우위)")
    a2.set_title("(b) TabPFN ÷ OLS — 같은 배치끼리")
    xgrid(a2)
    fig.suptitle("그림 4. 핵심 결과 — 미국 주식, 하루 앞(h=1) 예측, 2017-08 ~ 2026-10", x=0.02, ha="left",
                 fontsize=14, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, out, "fig4_main_result.png")


def vix_of(t: pd.DataFrame) -> pd.Series:
    d = t.drop_duplicates("tidx").set_index("tidx")
    return 100 * np.sqrt(np.exp(d["log_vix2"]) * 252)


def fig5_regimes(out: Path, w: pd.DataFrame, t: pd.DataFrame) -> None:
    vl = vix_of(t)
    tid = w.index.get_level_values("tidx")
    labs = ["VIX<15", "15–20", "20–30", "VIX>30"]
    reg = pd.cut(vl.reindex(tid).to_numpy(), [0, 15, 20, 30, 200], labels=labs)
    methods = ["ols_decomp", "tabpfn_decomp", "tabpfn_decomp_mvix"]
    g = w.groupby(reg, observed=True)[methods + ["har_asset"]].mean()
    g = g[methods].div(g["har_asset"], axis=0)
    n = pd.Series(tid).groupby(reg, observed=True).nunique()
    fig, ax = plt.subplots(figsize=(10, 4.8))
    width = 0.26
    for j, m in enumerate(methods):
        xs = np.arange(len(labs)) + (j - 1) * width
        bars_from_one(ax, xs, g[m].to_numpy(), [COLOR[family(m)]] * 4, width - 0.02,
                      hatches=["///" if m.endswith("mvix") else None] * 4)
    ax.axhline(1, color=INK2, linewidth=1)
    ax.set_xticks(range(len(labs)), [f"{l}\n(시점 {n[l]}개)" for l in labs])
    ax.set_ylim(0.68, 1.04)
    ax.set_ylabel("QLIKE 비율 (기준선 1 = 종목별 HAR)")
    h = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE),
         plt.Rectangle((0, 0), 1, 1, facecolor=ORANGE, hatch="///", edgecolor="white")]
    ax.legend(h, [LABEL[m] for m in methods], loc="lower left")
    ax.set_title("그림 5. 시장 상황(VIX 구간)별 성적 — 평상시엔 TabPFN이, 위기엔 분해 구조와 VIX가 이득을 만든다",
                 fontsize=12.5)
    ygrid(ax)
    fig.tight_layout()
    save(fig, out, "fig5_vix_regimes.png")


def fig6_cumulative(out: Path, w: pd.DataFrame, t: pd.DataFrame, vix: pd.Series) -> None:
    dates = t.drop_duplicates("tidx").set_index("tidx")["date"].pipe(pd.to_datetime)
    d1 = (w["ols_decomp"] - w["tabpfn_decomp"]).groupby(level="tidx").mean().cumsum()
    d2 = (w["har_asset"] - w["tabpfn_decomp_mvix"]).groupby(level="tidx").mean().cumsum()
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    hi = vix.loc[dates.min():dates.max()] > 30
    start = None
    for day, flag in hi.items():
        if flag and start is None:
            start = day
        if not flag and start is not None:
            ax.axvspan(start, day, color="#ededed", linewidth=0)
            start = None
    ax.plot(dates.reindex(d2.index), d2, color=GRAY, linewidth=2)
    ax.plot(dates.reindex(d1.index), d1, color=BLUE, linewidth=2)
    ax.text(dates.max(), d2.iloc[-1], "  TabPFN decomp + VIX\n  vs 종목별 HAR", va="center", fontsize=9, color=INK)
    ax.text(dates.max(), d1.iloc[-1], "  TabPFN decomp\n  vs OLS decomp", va="center", fontsize=9, color=INK)
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_ylabel("누적 QLIKE 감소량 (위로 갈수록 TabPFN 우위)")
    ax.set_title("그림 6. 이득이 언제 쌓였나 — 회색 띠는 VIX>30 기간", fontsize=12.5)
    ygrid(ax)
    fig.tight_layout(rect=(0, 0, 0.86, 1))
    save(fig, out, "fig6_cumulative_gain.png")


def fig7_assets(out: Path, w: pd.DataFrame) -> None:
    r = (w["tabpfn_decomp"].groupby(level="asset").mean() / w["ols_decomp"].groupby(level="asset").mean()).sort_values()
    k = int((r < 1).sum())
    fig, ax = plt.subplots(figsize=(7.5, 9))
    ax.barh(range(len(r)), r - 1, left=1, height=0.7, color=[ORANGE if v < 1 else BLUE for v in r],
            edgecolor="white", linewidth=1)
    ax.axvline(1, color=INK2, linewidth=1)
    ax.set_yticks(range(len(r)), r.index, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("TabPFN decomp ÷ OLS decomp (1보다 작으면 TabPFN 우위)")
    ax.set_title(f"그림 7. 종목별 비교 — {len(r)}종목 중 {k}종목에서 TabPFN 우위", fontsize=12.5)
    xgrid(ax)
    fig.tight_layout()
    save(fig, out, "fig7_per_asset.png")


def fig8_crypto(out: Path, root: Path) -> None:
    tb = pd.read_csv(root / "results/tabpfn_check/forecasts_h1.csv")
    ob = pd.read_csv(root / "results/baselines_ols/forecasts_h1_binance.csv")
    ob = ob.loc[ob["tidx"].isin(tb["tidx"].unique())]
    w = wide(tb, ob.loc[ob["method"].str.startswith("ols")]).dropna(
        subset=["har_asset", "har_pooled", "ols_panel", "ols_decomp", "tabpfn_panel", "tabpfn_decomp"])
    short = w["ols_ts"].isna()
    methods = ["har_pooled", "ols_decomp", "tabpfn_decomp", "ols_panel", "tabpfn_panel"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, mask, title in [(axes[0], ~short, f"(a) 이력이 충분한 종목 ({int((~short).sum())}건)"),
                            (axes[1], short, f"(b) 이력이 짧은 종목 ({int(short.sum())}건)")]:
        s = w.loc[mask]
        vals = [s[m].mean() / s["har_asset"].mean() for m in methods]
        bars_with_labels(ax, range(len(methods)), vals, [COLOR[family(m)] for m in methods], 0.6)
        ax.axhline(1, color=INK2, linestyle="--", linewidth=1)
        ax.set_xticks(range(len(methods)), [LABEL[m].replace(" ", "\n", 1) for m in methods], fontsize=9)
        ax.set_title(title)
        ax.set_ylim(0, 1.15)
        ygrid(ax)
    axes[0].set_ylabel("종목별 HAR 대비 QLIKE 비율")
    fig.suptitle("그림 8. 암호화폐 — TabPFN 고유 이득은 없고, '여러 종목을 함께 쓰는' 효과만 크다",
                 x=0.02, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, out, "fig8_crypto_pooling.png")


def ratio_ci_hac(w: pd.DataFrame, a: str, b: str, h: int, step: int = 5) -> tuple[float, float, float]:
    """Pooled loss ratio a/b with a 95% interval from the per-date mean difference.

    HAC (Bartlett) with ceil(h/step)-1 lags: origins are `step` days apart, so an h-day target
    overlaps the next ceil(h/step)-1 origins only (h=1, 5: none; h=22: 4).
    """
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from tfm_xs_vol.metrics import newey_west_var
    x = w[[a, b]].dropna()
    d = (x[a] - x[b]).groupby(level="tidx").mean().to_numpy()
    se = np.sqrt(newey_west_var(d, int(np.ceil(h / step)) - 1) / len(d))
    mb = x[b].mean()
    return x[a].mean() / mb, 1 + (d.mean() - 1.96 * se) / mb, 1 + (d.mean() + 1.96 * se) / mb


def load_horizons(root: Path) -> dict[int, pd.DataFrame]:
    """Wide QLIKE tables per horizon: TabPFN at h=1 and 5, OLS/HAR/LightGBM at h=1, 5, 22.

    lgbm120_*: LightGBM given TabPFN's own 120-day window, refit at every origin. Missing files are skipped.
    """
    res = root / "results"
    paths = {1: ["tabpfn_volare_s5/forecasts_h1.csv", "tabpfn_volare_s5_panel/forecasts_h1.csv",
                 "ols_volare_s5_L120/forecasts_h1.csv", "lgbm_volare_s5_h1/forecasts_h1.csv",
                 "lgbm120_volare_s5_h1/forecasts_h1.csv"],
             5: ["tabpfn_volare_s5_h5/forecasts_h5.csv", "lgbm120_volare_s5_h5/forecasts_h5.csv"],
             22: []}
    for h in (5, 22):
        paths[h] += [f"ols_volare_s5_L120_h{h}/forecasts_h{h}.csv", f"lgbm_volare_s5_h{h}/forecasts_h{h}.csv"]
    out = {}
    for h, ps in paths.items():
        f = pd.concat([pd.read_csv(res / p) for p in ps if (res / p).exists()], ignore_index=True)
        f = f.drop_duplicates(["asset", "tidx", "method"])
        out[h] = f.pivot_table(index=["asset", "tidx"], columns="method", values="qlike").dropna()
    return out


def build_fig9(ws: dict[int, pd.DataFrame]):
    """(a) loss vs per-asset HAR across horizons; (b) h=1 head-to-head within the decomp layout."""
    hs = [1, 5, 22]
    series = [  # (method, label, colour, linestyle, marker)
        ("lgbm_decomp_monthly", "LightGBM decomp", AQUA, "-", "o"),
        ("ols_decomp", "OLS decomp", BLUE, "-", "o"),
        ("ols_ts", "OLS ts (HAR+하락분산+VIX)", BLUE, ":", "s"),
        ("lgbm_panel_monthly", "LightGBM panel", AQUA, "--", "^"),
        ("ols_panel", "OLS panel", BLUE, "--", "^"),
    ]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.0), gridspec_kw={"width_ratios": [1.25, 1.0]})
    x = np.arange(len(hs))
    ends = []
    for k, (m, lab, c, ls, mk) in enumerate(series):
        off = (k - 2) * 0.05
        r = [ratio_ci_hac(ws[h], m, "har_asset", h) for h in hs]
        a1.errorbar(x + off, [v[0] for v in r], yerr=[[v[0] - v[1] for v in r], [v[2] - v[0] for v in r]],
                    color=c, ls=ls, marker=mk, ms=6, lw=1.8, capsize=0, elinewidth=1.0)
        ends.append([r[-1][0], lab, c])
    ends.sort(key=lambda e: e[0])  # spread end labels so they never touch (min gap in data units)
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.055)
    for y, lab, c in ends:
        a1.text(x[-1] + 0.2, y, lab, color=c, va="center", fontsize=10)
    th = [h for h in hs if "tabpfn_decomp" in ws[h]]
    tp = [ratio_ci_hac(ws[h], "tabpfn_decomp", "har_asset", h) for h in th]
    tx = np.array([hs.index(h) for h in th]) - 0.2
    a1.errorbar(tx, [v[0] for v in tp], yerr=[[v[0] - v[1] for v in tp], [v[2] - v[0] for v in tp]], color=ORANGE,
                marker="D", ms=7, lw=1.8, elinewidth=1.0)
    a1.text(tx[0], tp[0][1] - 0.012, "TabPFN decomp\n(h=22 미실행)", color=ORANGE, ha="center", va="top",
            fontsize=10)
    a1.axhline(1, color=GRAY, lw=1.2)
    yt = [0.8, 1.0, 1.2, 1.4, 1.6]
    a1.set_yticks(yt, ["0.8", "종목별 HAR 1.0", "1.2", "1.4", "1.6"])
    a1.set_xticks(x, [f"h={h}\n({lab})" for h, lab in zip(hs, ["1일", "1주", "1달"])])
    a1.set_xlim(-0.85, 3.45)
    a1.set_ylim(0.74, 1.78)
    a1.set_ylabel("QLIKE 손실비, 종목별 HAR 대비 (낮을수록 좋음)")
    a1.set_title("a  decomp는 예측 기간이 길어져도 유지, panel은 무너짐")
    ygrid(a1)

    comps = [("tabpfn_decomp", "lgbm120_decomp_origin", "TabPFN ÷ LightGBM\n(같은 최근 120일)", ORANGE),
             ("tabpfn_decomp", "lgbm_decomp_monthly", "TabPFN ÷ LightGBM\n(전체 이력)", ORANGE),
             ("lgbm120_decomp_origin", "lgbm_decomp_monthly", "LightGBM 120일\n÷ 전체 이력", AQUA),
             ("tabpfn_decomp", "ols_decomp", "TabPFN ÷ OLS\n(같은 120일)", ORANGE)]
    for i, (a, b, lab, c) in enumerate(comps):
        for h, dy, mk, fill in ((1, -0.14, "o", c), (5, 0.14, "s", "white")):
            if a not in ws[h] or b not in ws[h]:
                continue
            r, lo, hi = ratio_ci_hac(ws[h], a, b, h)
            a2.plot([lo, hi], [i + dy, i + dy], color=c, lw=2.0, solid_capstyle="round")
            a2.plot([r], [i + dy], mk, color=c, mfc=fill, mew=1.8, ms=7)
            a2.text(hi + 0.002, i + dy, f"{r:.3f}", va="center", fontsize=10, color=INK)
    a2.plot([], [], "o", color=INK2, ms=7, label="h=1")
    a2.plot([], [], "s", color=INK2, mfc="white", mew=1.8, ms=7, label="h=5")
    a2.legend(loc="lower right", fontsize=10)
    a2.axvline(1, color=GRAY, lw=1.2)
    a2.set_yticks(range(len(comps)), [c[2] for c in comps])
    a2.invert_yaxis()
    a2.set_xlim(0.965, 1.06)
    a2.set_xlabel("손실비 (95% 구간), 모두 decomp 배치\n← 왼쪽 모델이 더 좋음")
    a2.set_title("b  같은 데이터면 TabPFN ≥ LightGBM, 긴 이력은 LightGBM 몫")
    xgrid(a2)
    fig.tight_layout(w_pad=3)
    return fig


def fig9_horizon_lgbm(out: Path, ws: dict[int, pd.DataFrame]) -> None:
    save(build_fig9(ws), out, "fig9_horizon_lgbm.png")


DIST_METHODS = [  # (method, label, colour, linestyle, marker); all in the decomp layout, market HAR
    ("tabpfn_decomp", "TabPFN (120일 문맥)", ORANGE, "-", "D"),
    ("lgbmq_decomp", "LightGBM 분위수 (전체 이력)", AQUA, "-", "^"),
    ("lgbmq120_decomp", "LightGBM 분위수 (같은 120일)", AQUA, "--", "^"),
    ("lgbm_decomp", "LightGBM 평균+정규 (전체 이력)", GRAY, "-", "o"),
    ("ols_decomp", "OLS 평균+정규 (같은 120일)", BLUE, "-", "s"),
]


def load_dist_scores(root: Path) -> dict[int, pd.DataFrame]:
    """Per-row PIT and CRPS of the log-RV predictive distribution (from the distribution evaluation)."""
    d = root / "results" / "dist_scores"
    return {h: pd.read_csv(d / f"dist_scores_h{h}.csv") for h in (1, 5) if (d / f"dist_scores_h{h}.csv").exists()}


def build_fig10(sc: dict[int, pd.DataFrame]):
    """(a) upper-tail calibration, h=1; (b) 99% exceedance overall vs VIX>30; (c) CRPS relative to TabPFN."""
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(16.5, 5.2), gridspec_kw={"width_ratios": [1.0, 1.15, 1.1]})
    d1 = sc[1]
    alphas = np.array([0.2, 0.1, 0.05, 0.025, 0.01])
    a1.plot(alphas, alphas, color=GRAY, lw=1.2, label="완벽한 보정 (대각선)")
    for m, lab, c, ls, mk in DIST_METHODS:
        p = d1.loc[d1.method == m, "pit"].to_numpy()
        a1.plot(alphas, [(p > 1 - a).mean() for a in alphas], color=c, ls=ls, marker=mk, ms=6, lw=1.8, label=lab)
    a1.set_xscale("log"); a1.set_yscale("log")
    ticks = [0.01, 0.025, 0.05, 0.1, 0.2]
    a1.set_xticks(ticks, ["1%", "2.5%", "5%", "10%", "20%"]); a1.set_yticks(ticks, ["1%", "2.5%", "5%", "10%", "20%"])
    a1.minorticks_off()
    a1.set_xlabel("명목 상단 꼬리 확률 (예: 1% = 99% 분위수)")
    a1.set_ylabel("실제로 그 분위수를 넘은 비율")
    a1.set_title("a  상단 꼬리 보정 (h=1)")
    a1.legend(loc="lower right", fontsize=9.5)
    ygrid(a1)

    lvl = 100 * np.sqrt(np.exp(d1["log_vix2"]) * 252)
    x = np.arange(len(DIST_METHODS)); w = 0.4
    for k, (m, lab, c, ls, mk) in enumerate(DIST_METHODS):
        sel = d1.method == m
        allr = (d1.loc[sel, "pit"] > 0.99).mean() * 100
        st = (d1.loc[sel & (lvl > 30), "pit"] > 0.99).mean() * 100
        a2.bar(k - w / 2, allr, w, color=c, alpha=0.55)
        a2.bar(k + w / 2, st, w, color=c, hatch="//", edgecolor="white")
        a2.text(k - w / 2, allr + 0.12, f"{allr:.1f}", ha="center", fontsize=10, color=INK)
        a2.text(k + w / 2, st + 0.12, f"{st:.1f}", ha="center", fontsize=10, color=INK)
    a2.axhline(1, color=GRAY, lw=1.2, ls="--", label="목표 1%")
    short = {"tabpfn_decomp": "TabPFN\n120일", "lgbmq_decomp": "GBM 분위\n전체 이력", "lgbmq120_decomp": "GBM 분위\n120일",
             "lgbm_decomp": "GBM 정규\n전체 이력", "ols_decomp": "OLS 정규\n120일"}
    a2.set_xticks(x, [short.get(m, m) for m, *_ in DIST_METHODS], fontsize=9.5)
    a2.set_ylabel("99% 분위수 초과율 (%)")
    a2.bar(np.nan, np.nan, color=INK2, alpha=0.55, label="전체 기간")
    a2.bar(np.nan, np.nan, color=INK2, hatch="//", edgecolor="white", label="VIX>30")
    a2.legend(loc="upper left", fontsize=10)
    a2.set_title("b  변동성 VaR(99%) 초과율, h=1")
    ygrid(a2)

    ref = "tabpfn_decomp"
    rows = [m for m, *_ in DIST_METHODS if m != ref]
    for i, m in enumerate(rows):
        lab, c = next((lab, c) for mm, lab, c, *_ in DIST_METHODS if mm == m)
        for h, dy, mk, fill in ((1, -0.14, "o", c), (5, 0.14, "s", "white")):
            if h not in sc:
                continue
            w_ = sc[h].pivot_table(index=["asset", "tidx"], columns="method", values="crps")
            r, lo, hi = ratio_ci_hac(w_, m, ref, h)
            a3.plot([lo, hi], [i + dy, i + dy], color=c, lw=2.0, solid_capstyle="round")
            a3.plot([r], [i + dy], mk, color=c, mfc=fill, mew=1.8, ms=7)
            a3.text(hi + 0.0015, i + dy, f"{r:.3f}", va="center", fontsize=10, color=INK)
    a3.plot([], [], "o", color=INK2, ms=7, label="h=1"); a3.plot([], [], "s", color=INK2, mfc="white", mew=1.8, ms=7, label="h=5")
    a3.legend(loc="lower left", fontsize=10)
    a3.axvline(1, color=GRAY, lw=1.2)
    a3.set_yticks(range(len(rows)), [next(lab for mm, lab, *_ in DIST_METHODS if mm == m).replace(" (", "\n(") for m in rows])
    a3.invert_yaxis()
    a3.set_xlabel("CRPS ÷ TabPFN (95% 구간)\n1보다 크면 TabPFN의 분포가 더 정확 →")
    a3.set_title("c  분포 점수(CRPS): 같은 데이터면 TabPFN ≥ 분위수 GBM")
    xgrid(a3)
    fig.tight_layout(w_pad=2.5)
    return fig


def fig10_distribution(out: Path, sc: dict[int, pd.DataFrame]) -> None:
    save(build_fig10(sc), out, "fig10_distribution.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="repo root")
    ap.add_argument("--out", default="docs/figures")
    a = ap.parse_args()
    root = Path(a.root)
    out = root / a.out
    out.mkdir(parents=True, exist_ok=True)
    setup_fonts()

    eq = pd.read_parquet(root / "data/processed/volare_stocks_panel.parquet")
    cr = pd.read_parquet(root / "data/processed/binance_panel.parquet")
    for d in (eq, cr):
        d["date"] = pd.to_datetime(d["date"])
    raw = pd.read_csv(root / "data/raw/VIXCLS.csv")
    vix = pd.Series(pd.to_numeric(raw.iloc[:, 1], errors="coerce").to_numpy(),
                    index=pd.to_datetime(raw.iloc[:, 0])).dropna()

    fig0_layouts(out)
    fig1_data(out, eq, cr, vix)
    fig2_decomp(out, eq)
    w, t = load_main(root)
    fig3_layouts(out, w, t)
    fig4_main(out, w)
    fig5_regimes(out, w, t)
    fig6_cumulative(out, w, t, vix)
    fig7_assets(out, w)
    fig8_crypto(out, root)
    if (root / "results/lgbm_volare_s5_h22").exists():
        fig9_horizon_lgbm(out, load_horizons(root))
    if (root / "results/dist_scores/dist_scores_h1.csv").exists():
        fig10_distribution(out, load_dist_scores(root))


if __name__ == "__main__":
    main()
