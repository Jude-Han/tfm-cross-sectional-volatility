#!/usr/bin/env python
"""English, print-sized figures for the paper (ACM sigconf: column 3.33 in, page width 7.0 in).

    python scripts/make_paper_figures.py                  # from the repo root -> paper/figures/*.pdf

Inputs (all produced earlier in the repo):
    data/processed/volare_stocks_panel.parquet, data/processed/binance_panel.parquet, data/raw/VIXCLS.csv
    results/<run>/forecasts_h{1,5,22}.csv   (TabPFN, OLS, LightGBM, HAR; see RUNS below)
    results/dist_scores/dist_scores_h{1,5}.csv, dist_scores_h5_L250.csv   (per-row PIT and CRPS)

Every loss ratio is pooled over the common (asset, origin) set. 95% intervals and DM p-values use the
per-origin mean loss difference with a Bartlett HAC variance of ceil(h/5)-1 lags (origins are 5 trading
days apart, so only h=22 targets overlap).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy import stats

# --- style -------------------------------------------------------------------------------------
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8c8c8c"   # OLS, TabPFN, LightGBM, HAR
INK, INK2, GRID, SHADE = "#191919", "#5c5c5c", "#e6e6e6", "#e9e9e9"
COL1, COL2 = 3.33, 7.0  # ACM sigconf column and page widths (in)
FAM = {"ols": BLUE, "tabpfn": ORANGE, "lgbm": AQUA, "har": GRAY}
SMALL = 6.5  # annotation / tick size (pt); 8 pt for titles and axis labels


def _otf_to_ttf(src: str, dst: Path) -> None:
    """Convert a CFF-flavoured OpenType font to TrueType outlines (so PDFs can embed it as Type 42)."""
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import TTFont, newTable
    f = TTFont(src)
    order = f.getGlyphOrder()
    gs = f.getGlyphSet()
    quad = {}
    for name in gs.keys():
        pen = TTGlyphPen(gs)
        gs[name].draw(Cu2QuPen(pen, 1.0, reverse_direction=True))
        quad[name] = pen.glyph()
    f["loca"] = newTable("loca")
    f["glyf"] = glyf = newTable("glyf")
    glyf.glyphOrder = order
    glyf.glyphs = quad
    del f["CFF "]
    if "VORG" in f:
        del f["VORG"]
    glyf.compile(f)
    hmtx = f["hmtx"]
    for name, g in glyf.glyphs.items():
        if hasattr(g, "xMin"):
            hmtx[name] = (hmtx[name][0], g.xMin)
    maxp = f["maxp"] = newTable("maxp")
    maxp.tableVersion = 0x00010000
    for k in ("maxZones", "maxTwilightPoints", "maxStorage", "maxFunctionDefs", "maxInstructionDefs",
              "maxStackElements", "maxSizeOfInstructions", "maxComponentElements"):
        setattr(maxp, k, 1 if k == "maxZones" else 0)
    maxp.compile(f)
    post = f["post"]
    post.formatType, post.extraNames, post.mapping, post.glyphOrder = 2.0, [], {}, order
    f.sfntVersion = "\000\001\000\000"
    f.save(dst)


def _register_biolinum() -> str:
    """Use Linux Biolinum (the sans face of the ACM template) when its files are installed.

    The OpenType files have CFF outlines; they are converted once to TrueType in ~/.cache so that
    the PDF embeds proper Type 42 fonts. Falls back to DejaVu Sans if the fonts are not found."""
    import glob
    from matplotlib import font_manager
    pats = ["/usr/share/fonts/**/LinBiolinum_R*.otf", "/usr/share/texlive/**/LinBiolinum_R*.otf",
            "/usr/local/texlive/**/LinBiolinum_R*.otf", str(Path.home() / "Library/Fonts/LinBiolinum_R*.otf"),
            "/Library/Fonts/LinBiolinum_R*.otf", "/opt/homebrew/share/fonts/**/LinBiolinum_R*.otf"]
    found = sorted({Path(f).name: f for p in pats for f in glob.glob(p, recursive=True)}.values())
    if not found:
        return "DejaVu Sans"
    cache = Path.home() / ".cache" / "tfm-xs-vol-fonts"
    cache.mkdir(parents=True, exist_ok=True)
    for f in found:
        ttf = cache / (Path(f).stem + ".ttf")
        try:
            if not ttf.exists():
                _otf_to_ttf(f, ttf)
            font_manager.fontManager.addfont(str(ttf))
        except Exception:  # conversion failed: embed the OTF as Type 3 instead
            font_manager.fontManager.addfont(f)
            plt.rcParams["pdf.fonttype"] = 3
    return "Linux Biolinum O"


def style() -> None:
    plt.rcParams["pdf.fonttype"] = 42
    fam = _register_biolinum()
    fonttype = plt.rcParams["pdf.fonttype"]
    plt.rcParams.update({
        "font.family": [fam, "DejaVu Sans"], "mathtext.fontset": "custom",
        "mathtext.rm": fam, "mathtext.it": f"{fam}:italic", "mathtext.bf": f"{fam}:bold",
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": SMALL,
        "xtick.labelsize": SMALL, "ytick.labelsize": SMALL,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "axes.edgecolor": "#9a9a9a", "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.direction": "out", "ytick.direction": "out", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.titlelocation": "left", "axes.titleweight": "normal", "axes.titlecolor": INK,
        "axes.titlepad": 4, "legend.frameon": False, "legend.handlelength": 1.6, "legend.borderaxespad": 0.3,
        "axes.unicode_minus": True, "lines.linewidth": 1.2, "pdf.fonttype": fonttype,
        "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def title(ax, letter: str, text: str, **kw):
    """Panel title with a bold panel letter in front."""
    ax.set_title((rf"$\mathbf{{{letter}}}$   " if letter else "") + text, **kw)


def shade_stress(ax, vix: pd.Series, lo, hi, thr: float = 30) -> None:
    flag = vix.loc[lo:hi] > thr
    start = None
    for day, f in flag.items():
        if f and start is None:
            start = day
        if not f and start is not None:
            ax.axvspan(start, day, color=SHADE, lw=0, zorder=0)
            start = None


def spread(vals: list[float], gap: float) -> list[float]:
    """Push sorted label positions apart by at least `gap` (keeps order)."""
    order = np.argsort(vals)
    out = np.array(vals, float)
    for i in range(1, len(order)):
        out[order[i]] = max(out[order[i]], out[order[i - 1]] + gap)
    return list(out)


# --- statistics --------------------------------------------------------------------------------
def nw_var(d: np.ndarray, lags: int) -> float:
    """Bartlett (Newey-West) long-run variance of a series."""
    d = d - d.mean()
    n = len(d)
    v = d @ d / n
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (d[k:] @ d[:-k]) / n
    return v


def ratio_ci(w: pd.DataFrame, a: str, b: str, h: int, step: int = 5):
    """Pooled loss ratio a/b, 95% interval and two-sided DM p from per-origin mean differences."""
    x = w[[a, b]].dropna()
    d = (x[a] - x[b]).groupby(level="tidx").mean().to_numpy()
    se = np.sqrt(nw_var(d, int(np.ceil(h / step)) - 1) / len(d))
    mb = x[b].mean()
    p = 2 * stats.norm.sf(abs(d.mean() / se))
    return x[a].mean() / mb, 1 + (d.mean() - 1.96 * se) / mb, 1 + (d.mean() + 1.96 * se) / mb, p


def pfmt(p: float) -> str:
    return "p<0.001" if p < 0.001 else f"p={p:.3f}" if p < 0.1 else f"p={p:.2f}"


# --- data --------------------------------------------------------------------------------------
RUNS = {  # horizon -> result files whose methods are pooled into one wide QLIKE table
    1: ["tabpfn_volare_s5/forecasts_h1.csv", "tabpfn_volare_s5_panel/forecasts_h1.csv",
        "ols_volare_s5_L120/forecasts_h1.csv", "lgbm_volare_s5_h1/forecasts_h1.csv",
        "lgbm120_volare_s5_h1/forecasts_h1.csv", "lgbmq_volare_s5_h1/forecasts_h1.csv",
        "lgbmq120_volare_s5_h1/forecasts_h1.csv"],
    5: ["tabpfn_volare_s5_h5/forecasts_h5.csv", "ols_volare_s5_L120_h5/forecasts_h5.csv",
        "lgbm_volare_s5_h5/forecasts_h5.csv", "lgbm120_volare_s5_h5/forecasts_h5.csv",
        "lgbm250_volare_s5_h5/forecasts_h5.csv", "lgbmq_volare_s5_h5/forecasts_h5.csv",
        "lgbmq120_volare_s5_h5/forecasts_h5.csv", "lgbmq250_volare_s5_h5/forecasts_h5.csv"],
    22: ["ols_volare_s5_L120_h22/forecasts_h22.csv", "lgbm_volare_s5_h22/forecasts_h22.csv"],
}
RENAME = {  # runs whose method names collide with another run's
    "tabpfn_volare_s5_h5_L250/forecasts_h5.csv": {"tabpfn_decomp": "tabpfn250_decomp",
                                                  "tabpfn_decomp_mvix": "tabpfn250_decomp_mvix"},
    "ols_volare_s5_L250_h5_q/forecasts_h5.csv": {"ols_decomp": "ols250_decomp", "ols_decomp_mvix": "ols250_decomp_mvix"},
}


def load_wide(res: Path) -> tuple[dict[int, pd.DataFrame], pd.DataFrame]:
    out, meta = {}, None
    for h, files in RUNS.items():
        extra = [k for k in RENAME if k.endswith(f"_h{h}.csv")]
        frames = []
        for f in files + extra:
            if not (res / f).exists():
                continue
            x = pd.read_csv(res / f)
            x["method"] = x["method"].replace(RENAME.get(f, {}))
            frames.append(x)
            if h == 1 and meta is None and "log_vix2" in x:
                meta = x.drop_duplicates("tidx").set_index("tidx")[["date", "log_vix2"]]
        f = pd.concat(frames, ignore_index=True).drop_duplicates(["asset", "tidx", "method"])
        out[h] = f.pivot_table(index=["asset", "tidx"], columns="method", values="qlike")
    meta["date"] = pd.to_datetime(meta["date"])
    meta["vix"] = 100 * np.sqrt(np.exp(meta["log_vix2"]) * 252)
    return out, meta


def full(w: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return w[[c for c in cols if c in w]].dropna()


# --- Figure: row layouts -----------------------------------------------------------------------
CTX, QRY = "#c9d6e6", "#3d3d3d"


def fig_layouts():
    fig, axes = plt.subplots(1, 3, figsize=(COL1, 1.6))
    specs = [("ts (per asset)", "ts", "target: log RV"), ("panel (pooled)", "panel", "target: log RV"),
             ("decomp (pooled)", "decomp", "target: U = log RV − M")]
    for ax, (ttl, mode, tgt) in zip(axes, specs):
        rows = 5
        for r in range(rows):
            for c in range(7):
                if mode == "ts":
                    ctx, q = (r == 0 and c <= 5), (r == 0 and c == 6)
                else:
                    ctx, q = 2 <= c <= 5, c == 6
                fc = QRY if q else (CTX if ctx else "white")
                ax.add_patch(Rectangle((c, rows - 1 - r), 0.86, 0.8, facecolor=fc, edgecolor="#c4c4c4", lw=0.4))
            ax.text(-0.45, rows - 1 - r + 0.4, "ABCDE"[r], ha="center", va="center", color=INK2, fontsize=SMALL)
        if mode == "decomp":
            for c in range(7):
                ax.add_patch(Rectangle((c, -1.15), 0.86, 0.8, facecolor="white", edgecolor=INK2, lw=0.4,
                                       hatch="//////"))
            ax.text(-0.45, -0.75, "M", ha="center", va="center", color=INK, fontsize=SMALL)
        ax.text(3.0, -1.6, "past  →  t", ha="center", va="top", color=INK2, fontsize=SMALL)
        ax.set_xlim(-0.9, 7.1)
        ax.set_ylim(-2.4, 5.0)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(ttl, fontsize=8, loc="center", pad=2)
        ax.text(3.0, -2.7, tgt, ha="center", va="top", fontsize=SMALL, color=INK)
    hs = [Patch(facecolor=CTX, edgecolor="#c4c4c4", lw=0.4), Patch(facecolor=QRY),
          Patch(facecolor="white", edgecolor=INK2, hatch="//////", lw=0.4)]
    fig.legend(hs, ["context (labelled)", "query", "market level M (HAR)"], loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.12), handlelength=1.0, columnspacing=0.8, handletextpad=0.4)
    fig.subplots_adjust(left=0.02, right=0.99, top=0.88, bottom=0.22, wspace=0.08)
    return fig


# --- Figure: data and the decomposition --------------------------------------------------------
def fig_data(eq: pd.DataFrame, vix: pd.Series, first_origin: pd.Timestamp):
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(COL2 - 0.1, 1.9), gridspec_kw={"width_ratios": [1.4, 1, 1]})
    m = eq.groupby("date")["rv"].mean()
    vol = (np.sqrt(m * 252) * 100).rolling(20).mean()
    v = vix.loc[vol.index.min():vol.index.max()].rolling(20).mean()
    a1.axvspan(first_origin, vol.index.max(), color=SHADE, lw=0, zorder=0)
    a1.plot(v.index, v, color=GRAY, lw=0.9, label="VIX")
    a1.plot(vol.index, vol, color=INK, lw=1.0, label="RV, 40-stock mean")
    a1.text(first_origin + pd.Timedelta(days=60), 3, "evaluation period →", color=INK2, fontsize=SMALL, va="bottom")
    a1.set_ylim(0, 100)
    a1.legend(loc="upper right", handlelength=1.0)
    a1.set_ylabel("annualised vol. (%)")
    a1.xaxis.set_major_locator(matplotlib.dates.YearLocator(2))
    a1.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    title(a1, "a", "Volatility clusters (20-day means)")
    grid(a1)

    d = eq.copy()
    d["lrv"] = np.log(d["rv"])
    d["m"] = d.groupby("date")["lrv"].transform("mean")
    d["u"] = d["lrv"] - d["m"]
    d = d.loc[(d["date"] >= "2020-01-02") & (d["date"] <= "2020-06-30")]
    show = ["GE", "NVDA", "XOM", "MSFT", "VZ"]
    ys, xs = [], None
    for s in show:
        g = d.loc[d["asset"] == s].set_index("date")
        a2.plot(g.index, g["lrv"].rolling(5).mean(), color="#b9b9b9", lw=0.7)
        a3.plot(g.index, g["u"].rolling(5).mean(), color="#b9b9b9", lw=0.7)
        ys.append(g["u"].rolling(5).mean().iloc[-1])
        xs = g.index[-1]
    for s, yv in zip(show, spread(ys, 0.6)):
        a3.text(xs + pd.Timedelta(days=3), yv, s, fontsize=SMALL, color=INK2, va="center")
    mm = d.groupby("date")["m"].first().rolling(5).mean()
    a2.plot(mm.index, mm, color=INK, lw=1.3, label="M (cross-sectional mean)")
    a2.plot([], [], color="#b9b9b9", lw=0.7, label="five stocks")
    a2.legend(loc="upper left")
    a3.axhline(0, color=INK, lw=0.9)
    a2.set_ylabel("log RV (5-day mean)")
    a3.set_ylabel("U = log RV − M")
    title(a2, "b", "2020 H1: stocks move with M")
    title(a3, "c", "…relative levels U stay put")
    lo, hi = a2.get_ylim()
    a2.set_ylim(lo, hi + 0.25 * (hi - lo))
    lo, hi = a2.get_ylim()
    half = (hi - lo) / 2
    a3.set_ylim(-half, half)  # same span as panel b, so the two are comparable by eye
    for ax in (a2, a3):
        ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=[1, 3, 5]))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
        ax.set_xlim(pd.Timestamp("2020-01-02"), pd.Timestamp("2020-07-28"))
        grid(ax)
    fig.subplots_adjust(wspace=0.42)
    return fig


# --- Figure: main h=1 comparison vs per-asset HAR ----------------------------------------------
MAIN_ROWS = [  # (method, label, family, marker, group)
    ("har_pooled", "HAR, pooled coef.", "har", "o", "baselines"),
    ("ols_ts", "OLS ts (HAR+RS⁻+VIX)", "ols", "s", "baselines"),
    ("ols_panel", "OLS", "ols", "o", "panel"),
    ("lgbm_panel_monthly", "LightGBM", "lgbm", "o", "panel"),
    ("tabpfn_panel", "TabPFN", "tabpfn", "o", "panel"),
    ("ols_decomp", "OLS", "ols", "o", "decomp"),
    ("lgbm_decomp_monthly", "LightGBM", "lgbm", "o", "decomp"),
    ("tabpfn_decomp", "TabPFN", "tabpfn", "o", "decomp"),
    ("ols_decomp_mvix", "OLS", "ols", "D", "decomp + VIX"),
    ("lgbm_decomp_monthly_mvix", "LightGBM", "lgbm", "D", "decomp + VIX"),
    ("tabpfn_decomp_mvix", "TabPFN", "tabpfn", "D", "decomp + VIX"),
]


def fig_main(ws: dict[int, pd.DataFrame]):
    fig, ax = plt.subplots(figsize=(COL1 - 0.62, 2.75))
    w = full(ws[1], ["har_asset"] + [r[0] for r in MAIN_ROWS])
    y, yt, yl, heads, last = 0.0, [], [], [], None
    for m, lab, fam, mk, grp in MAIN_ROWS:
        if grp != last:
            y += 0.45 if last is not None else 0
            heads.append((y, grp))
            y += 0.9
            last = grp
        r, lo, hi, p = ratio_ci(w, m, "har_asset", 1)
        c = FAM[fam]
        ax.plot([lo, hi], [y, y], color=c, lw=1.5, solid_capstyle="round")
        ax.plot(r, y, mk, color=c, ms=4.2, mec="white", mew=0.5, zorder=3)
        ax.text(1.03, y, f"{r:.3f}", transform=ax.get_yaxis_transform(), va="center", ha="left",
                fontsize=SMALL, color=INK, fontweight="bold" if p < 0.05 else "normal")
        yt.append(y)
        yl.append(lab)
        y += 1
    for gy, g in heads:
        ax.text(-0.03, gy, g, transform=ax.get_yaxis_transform(), fontsize=SMALL, fontweight="bold",
                color=INK, va="center", ha="right")
    ax.text(1.03, -0.9, "ratio", transform=ax.get_yaxis_transform(), fontsize=SMALL, color=INK2,
            va="center", ha="left")
    ax.axvline(1, color=GRAY, lw=0.8, zorder=0)
    ax.set_yticks(yt, yl)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(y - 0.4, -1.4)
    ax.set_xlim(0.895, 1.045)
    ax.set_xticks([0.90, 0.95, 1.0])
    ax.set_xlabel("QLIKE ÷ per-asset HAR, 95% CI   ← better")
    grid(ax, "x")
    return fig


# --- Figure: head-to-head ----------------------------------------------------------------------
H2H = [  # (a, b, label, colour)
    ("tabpfn_decomp", "ols_decomp", "TabPFN ÷ OLS", ORANGE),
    ("lgbm_decomp_monthly", "ols_decomp", "LightGBM(full) ÷ OLS", AQUA),
    ("tabpfn_decomp", "lgbm120_decomp_origin", "TabPFN ÷ LightGBM(120)", ORANGE),
    ("tabpfn_decomp", "lgbm_decomp_monthly", "TabPFN ÷ LightGBM(full)", ORANGE),
    ("lgbm120_decomp_origin", "lgbm_decomp_monthly", "LightGBM: 120 ÷ full", AQUA),
    ("tabpfn_decomp", "tabpfn_panel", "TabPFN: decomp ÷ panel", ORANGE),
    ("lgbm_decomp_monthly", "lgbm_panel_monthly", "LightGBM: decomp ÷ panel", AQUA),
    ("ols_decomp", "ols_panel", "OLS: decomp ÷ panel", BLUE),
]


def fig_h2h(ws: dict[int, pd.DataFrame]):
    fig, ax = plt.subplots(figsize=(COL1 - 0.58, 2.75))
    for i, (a, b, lab, c) in enumerate(H2H):
        for h, dy, mk, fill in ((1, -0.22, "o", c), (5, 0.22, "s", "white")):
            if a not in ws[h] or b not in ws[h]:
                continue
            r, lo, hi, p = ratio_ci(ws[h], a, b, h)
            ax.plot([lo, hi], [i + dy, i + dy], color=c, lw=1.5, solid_capstyle="round")
            ax.plot([r], [i + dy], mk, color=c, mfc=fill, mew=1.0, ms=4.0, zorder=3)
            ax.text(hi + 0.003, i + dy, f"{r:.3f}", va="center", fontsize=SMALL, color=INK)
    ax.plot([], [], "o", color=INK2, ms=4, label="h = 1")
    ax.plot([], [], "s", color=INK2, mfc="white", mew=1.0, ms=4, label="h = 5")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, handletextpad=0.3, columnspacing=1.0)
    ax.axvline(1, color=GRAY, lw=0.8, zorder=0)
    ax.axhline(4.5, color=GRID, lw=0.6)
    ax.set_yticks(range(len(H2H)), [h[2] for h in H2H])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(H2H) - 0.45, -0.55)
    ax.set_xlim(0.76, 1.10)
    ax.set_xlabel("loss ratio (95% CI)   ← left-hand model better")
    grid(ax, "x")
    return fig


# --- Figure: horizons --------------------------------------------------------------------------
HOR = [  # (method, label, colour, linestyle, marker)
    ("ols_panel", "OLS panel", BLUE, "--", "^"),
    ("lgbm_panel_monthly", "LightGBM panel", AQUA, "--", "^"),
    ("ols_ts", "OLS ts", BLUE, ":", "s"),
    ("ols_decomp", "OLS decomp", BLUE, "-", "o"),
    ("lgbm_decomp_monthly", "LightGBM decomp", AQUA, "-", "o"),
]


def fig_horizon(ws: dict[int, pd.DataFrame]):
    fig, ax = plt.subplots(figsize=(COL1, 2.35))
    hs = [1, 5, 22]
    x = np.arange(3)
    ends, top = [], 1.0
    for k, (m, lab, c, ls, mk) in enumerate(HOR):
        off = (k - 2) * 0.06
        r = [ratio_ci(ws[h], m, "har_asset", h) for h in hs]
        top = max(top, max(v[2] for v in r))
        ax.errorbar(x + off, [v[0] for v in r], yerr=[[v[0] - v[1] for v in r], [v[2] - v[0] for v in r]],
                    color=c, ls=ls, marker=mk, ms=3.6, lw=1.1, elinewidth=0.7, capsize=0,
                    mfc=c if ls == "-" else "white", mew=0.9)
        ends.append((r[-1][0], lab, c))
    for m, h, xo, fill in [("tabpfn_decomp", 1, -0.26, ORANGE), ("tabpfn_decomp", 5, 0.74, ORANGE),
                           ("tabpfn250_decomp", 5, 0.66, "white")]:
        r, lo, hi, _ = ratio_ci(ws[h], m, "har_asset", h)
        ax.errorbar([xo], [r], yerr=[[r - lo], [hi - r]], color=ORANGE, marker="D", ms=3.8, mfc=fill, mew=0.9,
                    elinewidth=0.7, lw=0)
    ax.annotate("TabPFN decomp (filled: 120-day\ncontext; open: 250-day)", xy=(0.66, 0.93), xytext=(-0.4, 0.80),
                fontsize=SMALL, color=ORANGE, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.5, shrinkB=3))
    for yv, (_, lab, c) in zip(spread([e[0] for e in ends], 0.072), ends):
        ax.text(2.18, yv, lab, color=c, va="center", fontsize=SMALL)
    ax.axhline(1, color=GRAY, lw=0.8, zorder=0)
    ax.set_yticks([0.8, 1.0, 1.2, 1.4], ["0.8", "HAR 1.0", "1.2", "1.4"])
    ax.set_xticks(x, ["h = 1 (day)", "h = 5 (week)", "h = 22 (month)"])
    ax.set_xlim(-0.45, 3.0)
    ax.set_ylim(0.72, top + 0.04)
    ax.set_ylabel("QLIKE ÷ per-asset HAR   ↓ better")
    grid(ax)
    return fig


# --- Figure: VIX regimes -----------------------------------------------------------------------
def fig_regimes(ws: dict[int, pd.DataFrame], meta: pd.DataFrame):
    methods = [("ols_decomp", "OLS decomp", BLUE, "o"), ("lgbm_decomp_monthly", "LightGBM decomp", AQUA, "o"),
               ("tabpfn_decomp", "TabPFN decomp", ORANGE, "o"), ("tabpfn_decomp_mvix", "TabPFN decomp + VIX", ORANGE, "D")]
    w = full(ws[1], ["har_asset"] + [m[0] for m in methods])
    labs = ["< 15", "15–20", "20–30", "> 30"]
    reg = pd.cut(meta["vix"], [0, 15, 20, 30, 200], labels=labs)
    tid = w.index.get_level_values("tidx")
    rg = reg.reindex(tid).to_numpy()
    fig, ax = plt.subplots(figsize=(COL1, 2.15))
    for j, (m, lab, c, mk) in enumerate(methods):
        xs, ys, lo, hi = [], [], [], []
        for i, l in enumerate(labs):
            r, a, b, _ = ratio_ci(w.loc[rg == l], m, "har_asset", 1)
            xs.append(i + (j - 1.5) * 0.14); ys.append(r); lo.append(a); hi.append(b)
        ax.errorbar(xs, ys, yerr=[np.subtract(ys, lo), np.subtract(hi, ys)], color=c, marker=mk, ms=3.8, lw=0,
                    elinewidth=0.9, mfc=c if mk == "o" else "white", mew=0.9, label=lab)
    n = pd.Series(tid).groupby(rg).nunique()
    ax.axhline(1, color=GRAY, lw=0.8, zorder=0)
    ax.set_xticks(range(4), [f"{l}\n({n[l]} origins)" for l in labs])
    ax.set_xlabel("VIX at the forecast origin")
    ax.set_ylabel("QLIKE ÷ per-asset HAR   ↓ better")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, handletextpad=0.2, columnspacing=0.8)
    grid(ax)
    return fig


# --- Figure: when the gains accrued ------------------------------------------------------------
def fig_cumulative(ws: dict[int, pd.DataFrame], meta: pd.DataFrame, vix: pd.Series):
    w = full(ws[1], ["har_asset", "ols_decomp_mvix", "lgbm_decomp_monthly_mvix", "tabpfn_decomp_mvix",
                     "ols_decomp", "lgbm_decomp_monthly", "tabpfn_decomp"])
    dates = meta["date"]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(COL1, 3.0), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]})
    for ax in (a1, a2):
        shade_stress(ax, vix, dates.min(), dates.max())

    def cum(a, b):
        s = (w[b] - w[a]).groupby(level="tidx").mean().cumsum()
        return dates.reindex(s.index), s

    for m, lab, c in [("tabpfn_decomp_mvix", "TabPFN", ORANGE), ("lgbm_decomp_monthly_mvix", "LightGBM", AQUA),
                      ("ols_decomp_mvix", "OLS", BLUE)]:
        a1.plot(*cum(m, "har_asset"), color=c, lw=1.0, label=lab)
    a1.legend(loc="upper left", ncol=3, handletextpad=0.3, columnspacing=0.8, handlelength=1.2)
    a1.set_ylabel("cum. QLIKE gain")
    title(a1, "a", "decomp + VIX vs per-asset HAR")
    for b, lab, c, ls in [("ols_decomp", "TabPFN − OLS", BLUE, "-"), ("lgbm_decomp_monthly", "TabPFN − LightGBM", AQUA, "--")]:
        a2.plot(*cum("tabpfn_decomp", b), color=c, lw=1.0, ls=ls, label=lab)
    a2.axhline(0, color=GRAY, lw=0.7)
    a2.legend(loc="upper left", handletextpad=0.3, handlelength=1.6)
    a2.set_ylabel("cum. QLIKE gain")
    title(a2, "b", "TabPFN decomp vs other learners (decomp)")
    for ax in (a1, a2):
        grid(ax)
    a2.set_xlim(dates.min() - pd.Timedelta(days=30), dates.max() + pd.Timedelta(days=30))
    a2.xaxis.set_major_locator(matplotlib.dates.YearLocator(2))
    a2.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    fig.subplots_adjust(hspace=0.32)
    return fig


# --- Figure: context length --------------------------------------------------------------------
WIN = {  # model -> {window: (column in the h=5 QLIKE table, method in the CRPS table)}
    "TabPFN": {"120": ("tabpfn_decomp", "tabpfn_decomp"), "250": ("tabpfn250_decomp", "tabpfn250_decomp")},
    "LightGBM quantile": {"120": ("lgbmq120_decomp_origin", "lgbmq120_decomp"),
                          "250": ("lgbmq250_decomp_origin", "lgbmq250_decomp"),
                          "full": ("lgbmq_decomp_monthly", "lgbmq_decomp")},
    "LightGBM mean + Gaussian": {"120": ("lgbm120_decomp_origin", "lgbm120_decomp"),
                                 "250": ("lgbm250_decomp_origin", "lgbm250_decomp"),
                                 "full": ("lgbm_decomp_monthly", "lgbm_decomp")},
    "OLS mean + Gaussian": {"120": ("ols_decomp", "ols_decomp"), "250": ("ols250_decomp", "ols250_decomp")},
}
WSTYLE = {"TabPFN": (ORANGE, "-", "D", ORANGE), "LightGBM quantile": (AQUA, "-", "^", AQUA),
          "LightGBM mean + Gaussian": (AQUA, "--", "o", "white"), "OLS mean + Gaussian": (BLUE, ":", "s", "white")}


def load_crps(res: Path, h: int) -> pd.DataFrame:
    names = [f"dist_scores_h{h}.csv"] + (["dist_scores_h5_L250.csv"] if h == 5 else [])
    sc = pd.concat([pd.read_csv(res / "dist_scores" / n) for n in names if (res / "dist_scores" / n).exists()])
    return sc.drop_duplicates(["asset", "tidx", "method"])


def fig_context(ws: dict[int, pd.DataFrame], crps5: pd.DataFrame):
    c = crps5.pivot_table(index=["asset", "tidx"], columns="method", values="crps")
    wins = ["120", "250", "full"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL2 - 0.15, 2.15))
    for ax, tab, idx, base in ((a1, ws[5], 0, "lgbm_decomp_monthly"), (a2, c, 1, "lgbmq_decomp")):
        cols = [v[idx] for d in WIN.values() for v in d.values()]
        t = full(tab, list(dict.fromkeys(cols + [base])))
        for k, (model, d) in enumerate(WIN.items()):
            col, ls, mk, fill = WSTYLE[model]
            xs, ys, lo, hi = [], [], [], []
            for i, wv in enumerate(wins):
                if wv not in d:
                    continue
                name = d[wv][idx]
                if name == base:
                    xs.append(i); ys.append(1.0); lo.append(1.0); hi.append(1.0)
                    continue
                r, l, u, _ = ratio_ci(t, name, base, 5)
                xs.append(i + (k - 1.5) * 0.06); ys.append(r); lo.append(l); hi.append(u)
            ax.errorbar(xs, ys, yerr=[np.subtract(ys, lo), np.subtract(hi, ys)], color=col, ls=ls, marker=mk, ms=4,
                        mfc=fill, mew=0.9, lw=1.5 if model == "TabPFN" else 1.0, elinewidth=0.7, label=model)
        ax.axhline(1, color=GRAY, lw=0.8, zorder=0)
        ax.set_xticks(range(3), ["last 120 days", "last 250 days", "full history"])
        ax.set_xlim(-0.3, 2.3)
        ax.set_xlabel("training / context window")
        grid(ax)
    a1.set_ylabel("QLIKE ÷ LightGBM mean (full)")
    title(a1, "a", "Point forecast, h = 5   (↓ better)")
    a2.set_ylabel("CRPS ÷ LightGBM quantile (full)")
    title(a2, "b", "Predictive distribution, h = 5   (↓ better)")
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=4, handletextpad=0.4, columnspacing=1.6)
    fig.subplots_adjust(wspace=0.28)
    return fig


# --- Figure: distribution ----------------------------------------------------------------------
DIST = [  # (method, label, colour, linestyle, marker, marker face)
    ("tabpfn_decomp", "TabPFN (120 d)", ORANGE, "--", "D", ORANGE),
    ("lgbmq_decomp", "LightGBM quantile (full)", AQUA, "-", "^", AQUA),
    ("lgbmq120_decomp", "LightGBM quantile (120 d)", AQUA, "--", "^", AQUA),
    ("lgbm_decomp", "LightGBM Gaussian (full)", AQUA, "-", "o", "white"),
    ("ols_decomp", "OLS Gaussian (120 d)", BLUE, "--", "s", "white"),
]


SHORT = {"tabpfn_decomp": "TabPFN", "lgbmq_decomp": "GBM-Q full", "lgbmq120_decomp": "GBM-Q 120 d",
         "lgbm_decomp": "GBM-N full", "ols_decomp": "OLS-N 120 d"}


def fig_distribution(d1: pd.DataFrame, d5: pd.DataFrame):
    fig = plt.figure(figsize=(COL2 - 0.1, 2.3))
    # a blank column between panels a and b holds panel b's row labels
    gs = fig.add_gridspec(1, 4, width_ratios=[1.0, 0.5, 0.85, 1.0], wspace=0.1, left=0.075, right=0.99)
    a1 = fig.add_subplot(gs[0])
    a2 = fig.add_subplot(gs[2])
    a3 = fig.add_subplot(gs[3], sharey=a2)
    alphas = np.array([0.2, 0.1, 0.05, 0.025, 0.01])
    for m, lab, c, ls, mk, fc in DIST:
        p = d1.loc[d1.method == m, "pit"].to_numpy()
        a1.plot(alphas, [(p > 1 - a).mean() for a in alphas], color=c, ls=ls, marker=mk, ms=3.4, mfc=fc, mew=0.9,
                lw=1.0, label=SHORT[m])
    a1.plot(alphas, alphas, color=GRAY, lw=0.8, zorder=0, label="ideal")
    a1.set_xscale("log")
    a1.set_yscale("log")
    tk = [0.01, 0.025, 0.05, 0.1, 0.2]
    a1.set_xticks(tk, ["1%", "2.5%", "5%", "10%", "20%"])
    a1.set_yticks(tk, ["1%", "2.5%", "5%", "10%", "20%"])
    a1.minorticks_off()
    a1.set_xlabel("nominal upper-tail probability")
    a1.set_ylabel("observed exceedance rate")
    a1.set_ylim(0.008, 0.62)
    a1.legend(loc="upper left", handlelength=2.0, labelspacing=0.25)
    title(a1, "a", "Upper-tail calibration, h = 1")
    grid(a1, "both")

    lvl = 100 * np.sqrt(np.exp(d1["log_vix2"]) * 252)
    bh = 0.36
    for k, (m, lab, c, ls, mk, fc) in enumerate(DIST):
        sel = d1.method == m
        allr = (d1.loc[sel, "pit"] > 0.99).mean() * 100
        st = (d1.loc[sel & (lvl > 30), "pit"] > 0.99).mean() * 100
        a2.barh(k - bh / 2, allr, bh, color=c, alpha=0.45, lw=0)
        a2.barh(k + bh / 2, st, bh, color=c, lw=0)
        a2.text(allr + 0.1, k - bh / 2, f"{allr:.1f}", va="center", fontsize=SMALL, color=INK)
        a2.text(st + 0.1, k + bh / 2, f"{st:.1f}", va="center", fontsize=SMALL, color=INK)
    a2.axvline(1, color=INK2, lw=0.8, ls=(0, (3, 2)))
    a2.text(1.08, -0.62, "target 1%", fontsize=SMALL, color=INK2, va="center")
    a2.set_yticks(range(len(DIST)), [r[1].replace(" (", "\n(") for r in DIST])
    a2.tick_params(axis="y", length=0)
    a2.set_ylim(len(DIST) - 0.45, -0.85)
    a2.set_xlim(0, 7.2)
    a2.set_xlabel("99% quantile breaches (%)")
    a2.legend([Patch(color=INK2, alpha=0.45), Patch(color=INK2)], ["all origins", "VIX > 30"], loc="upper right",
              handlelength=1.0, handletextpad=0.4)
    title(a2, "b", "Vol-VaR breaches, h = 1")
    grid(a2, "x")

    for i, (m, lab, c, ls, mk, fc) in enumerate(DIST):
        if m == "tabpfn_decomp":
            a3.plot([1], [i], "D", color=ORANGE, ms=4)
            a3.text(1.0015, i, "reference", va="center", fontsize=SMALL, color=INK2)
            continue
        for h, d, dy, mk2, fill in ((1, d1, -0.18, "o", c), (5, d5, 0.18, "s", "white")):
            wv = d.pivot_table(index=["asset", "tidx"], columns="method", values="crps")
            r, lo, hi, _ = ratio_ci(wv, m, "tabpfn_decomp", h)
            a3.plot([lo, hi], [i + dy, i + dy], color=c, lw=1.4, solid_capstyle="round")
            a3.plot([r], [i + dy], mk2, color=c, mfc=fill, mew=1.0, ms=3.8, zorder=3)
            a3.text(hi + 0.001, i + dy, f"{r:.3f}", va="center", fontsize=SMALL, color=INK)
    a3.plot([], [], "o", color=INK2, ms=4, label="h = 1")
    a3.plot([], [], "s", color=INK2, mfc="white", mew=1.0, ms=4, label="h = 5")
    a3.legend(loc="upper right", handletextpad=0.3)
    a3.axvline(1, color=GRAY, lw=0.8, zorder=0)
    plt.setp(a3.get_yticklabels(), visible=False)
    a3.tick_params(axis="y", length=0)
    a3.set_xlim(0.983, 1.024)
    a3.set_xlabel("CRPS ÷ TabPFN (95% CI)   TabPFN better →")
    title(a3, "c", "Distribution score (CRPS)")
    grid(a3, "x")
    return fig


# --- Appendix: per asset -----------------------------------------------------------------------
def fig_assets(ws: dict[int, pd.DataFrame]):
    w = full(ws[1], ["tabpfn_decomp", "ols_decomp", "lgbm_decomp_monthly"])
    g = w.groupby(level="asset").mean()
    r_ols = (g["tabpfn_decomp"] / g["ols_decomp"]).sort_values()
    r_gbm = (g["tabpfn_decomp"] / g["lgbm_decomp_monthly"]).reindex(r_ols.index)
    fig, ax = plt.subplots(figsize=(COL1, 5.7))
    y = np.arange(len(r_ols))
    ax.hlines(y, 1, r_ols, color=ORANGE, lw=0.6, alpha=0.6)
    ax.plot(r_ols, y, "o", color=ORANGE, ms=3.2, label=f"÷ OLS decomp ({int((r_ols < 1).sum())}/40 below 1)")
    ax.plot(r_gbm, y, "o", color=AQUA, mfc="white", mew=0.9, ms=3.2,
            label=f"÷ LightGBM decomp ({int((r_gbm < 1).sum())}/40 below 1)")
    ax.axvline(1, color=GRAY, lw=0.8, zorder=0)
    ax.set_yticks(y, r_ols.index)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(y) - 0.4, -0.6)
    ax.set_xlabel("TabPFN decomp QLIKE ratio, h = 1   ← TabPFN better")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), handletextpad=0.2)
    grid(ax, "x")
    return fig


# --- Appendix: crypto --------------------------------------------------------------------------
def fig_crypto(res: Path):
    tb = pd.read_csv(res / "tabpfn_check/forecasts_h1.csv")
    ob = pd.read_csv(res / "baselines_ols/forecasts_h1_binance.csv")
    ob = ob.loc[ob["tidx"].isin(tb["tidx"].unique()) & ob["method"].str.startswith("ols")]
    f = pd.concat([tb, ob], ignore_index=True)
    w = f.pivot_table(index=["asset", "tidx"], columns="method", values="qlike").dropna(
        subset=["har_asset", "har_pooled", "ols_panel", "ols_decomp", "tabpfn_panel", "tabpfn_decomp"])
    short = w["ols_ts"].isna()
    methods = [("har_pooled", "HAR\npooled", GRAY), ("ols_panel", "OLS\npanel", BLUE),
               ("tabpfn_panel", "TabPFN\npanel", ORANGE), ("ols_decomp", "OLS\ndecomp", BLUE),
               ("tabpfn_decomp", "TabPFN\ndecomp", ORANGE)]
    fig, ax = plt.subplots(figsize=(COL1, 2.0))
    bw = 0.38
    for k, (m, lab, c) in enumerate(methods):
        for mask, dx, alpha in ((~short, -bw / 2, 0.45), (short, bw / 2, 1.0)):
            s = w.loc[mask]
            v = s[m].mean() / s["har_asset"].mean()
            ax.bar(k + dx, v, bw, color=c, alpha=alpha, lw=0)
            ax.text(k + dx, v + 0.02, f"{v:.2f}", ha="center", fontsize=SMALL, color=INK)
    ax.axhline(1, color=INK2, lw=0.8, ls=(0, (3, 2)))
    ax.set_xticks(range(len(methods)), [m[1] for m in methods])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1.25)
    ax.set_ylabel("QLIKE ÷ per-asset HAR")
    ax.legend([Patch(color=INK2, alpha=0.45), Patch(color=INK2)],
              [f"long history ({int((~short).sum()):,} rows)", f"short history ({int(short.sum()):,} rows)"],
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, handlelength=1.0, handletextpad=0.4)
    grid(ax)
    return fig


# --- main --------------------------------------------------------------------------------------
def build_all(res: Path, panel: Path, binance_ok: bool, vix_csv: Path) -> dict[str, plt.Figure]:
    style()
    ws, meta = load_wide(res)
    raw = pd.read_csv(vix_csv)
    vix = pd.Series(pd.to_numeric(raw.iloc[:, 1], errors="coerce").to_numpy(), index=pd.to_datetime(raw.iloc[:, 0])).dropna()
    eq = pd.read_parquet(panel)
    eq["date"] = pd.to_datetime(eq["date"])
    d1, d5 = load_crps(res, 1), load_crps(res, 5)
    figs = {
        "fig_layouts": fig_layouts(),
        "fig_data": fig_data(eq, vix, meta["date"].min()),
        "fig_main": fig_main(ws),
        "fig_h2h": fig_h2h(ws),
        "fig_horizon": fig_horizon(ws),
        "fig_regimes": fig_regimes(ws, meta),
        "fig_cumulative": fig_cumulative(ws, meta, vix),
        "fig_context": fig_context(ws, d5),
        "fig_distribution": fig_distribution(d1, d5),
        "fig_assets": fig_assets(ws),
    }
    if binance_ok:
        figs["fig_crypto"] = fig_crypto(res)
    return figs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--panel", default="data/processed/volare_stocks_panel.parquet")
    ap.add_argument("--vix", default="data/raw/VIXCLS.csv")
    ap.add_argument("--out", default="paper/figures")
    ap.add_argument("--fmt", default="pdf")
    a = ap.parse_args()
    res, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    figs = build_all(res, Path(a.panel), (res / "tabpfn_check/forecasts_h1.csv").exists(), Path(a.vix))
    for name, fig in figs.items():
        fig.savefig(out / f"{name}.{a.fmt}")
        plt.close(fig)
        print("  ", out / f"{name}.{a.fmt}")


if __name__ == "__main__":
    main()
