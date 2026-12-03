"""Leakage-safe context sets for the four row layouts.

At forecast origin t (trading index), a row (j, s) may enter the context only if its
target is already observed:   tidx(s) + h <= t.

Layouts (W, L in trading days):
    ts     : asset i only,   t-h-W < s <= t-h                (rows = W)
    xs     : all assets,     s == t-h                        (rows = N)
    panel  : all assets,     t-h-L < s <= t-h                (rows = N*L)
    decomp : rows as panel, target U_h, cross-sectionally demeaned features
Queries are the rows with tidx == t (only asset i for `ts`).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

MODES = ("ts", "xs", "panel", "decomp")


@dataclass(frozen=True)
class ContextSpec:
    mode: str
    h: int
    W: int = 1000   # history length for `ts`
    L: int = 250    # lookback days for `panel` / `decomp`

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")


@dataclass
class Context:
    X_ctx: np.ndarray
    y_ctx: np.ndarray
    X_q: np.ndarray
    ctx_rows: pd.DataFrame   # keys of context rows (asset, tidx) for auditing
    q_rows: pd.DataFrame     # keys of query rows (asset, tidx, date)


def target_column(spec: ContextSpec) -> str:
    return f"U_{spec.h}" if spec.mode == "decomp" else f"y_{spec.h}"


def select_context_rows(df: pd.DataFrame, t: int, spec: ContextSpec, asset: str | None = None) -> pd.DataFrame:
    h = spec.h
    usable = df["tidx"] + h <= t
    if spec.mode == "ts":
        if asset is None:
            raise ValueError("`ts` layout needs an asset")
        mask = usable & (df["asset"] == asset) & (df["tidx"] > t - h - spec.W)
    elif spec.mode == "xs":
        mask = df["tidx"] == t - h
    else:  # panel, decomp
        mask = usable & (df["tidx"] > t - h - spec.L)
    return df.loc[mask]


def build_context(df: pd.DataFrame, t: int, spec: ContextSpec, features: list[str],
                  asset: str | None = None) -> Context:
    ycol = target_column(spec)
    ctx = select_context_rows(df, t, spec, asset).dropna(subset=features + [ycol])
    q = df.loc[df["tidx"] == t]
    if spec.mode == "ts":
        q = q.loc[q["asset"] == asset]
    q = q.dropna(subset=features)
    assert_no_leakage(ctx, t, spec.h)
    return Context(
        X_ctx=ctx[features].to_numpy(dtype=float),
        y_ctx=ctx[ycol].to_numpy(dtype=float),
        X_q=q[features].to_numpy(dtype=float),
        ctx_rows=ctx[["asset", "tidx"]].reset_index(drop=True),
        q_rows=q[["asset", "tidx", "date"]].reset_index(drop=True),
    )


def assert_no_leakage(ctx_rows: pd.DataFrame, t: int, h: int) -> None:
    if len(ctx_rows) and not (ctx_rows["tidx"].to_numpy() + h <= t).all():
        raise AssertionError("context contains a row whose target is not yet observed at t")
