"""
backtest.py
-----------
Turns a factor-score panel into a tradeable long/short portfolio and
simulates it through time.

Methodology:
  1. On each rebalance date, rank assets by factor score.
  2. Go long the top `pct` of names, short the bottom `pct`, equal-weighted
     within each leg (dollar-neutral: long leg and short leg each = 0.5x
     gross, so net exposure to the market is ~0 -- this isolates the
     factor's return from broad market beta, which is exactly what you
     want to be able to say in an interview: "this is a market-neutral
     long/short factor strategy").
  3. Hold positions until the next rebalance date, applying a simple
     transaction cost per unit turnover.
  4. Aggregate into a daily portfolio return series.

This is intentionally a "long-only research" style backtest (no look-ahead,
but also no borrow costs / margin modeling / slippage curves) -- it is
built to demonstrate the mechanics and to produce clean, explainable
performance metrics, not to be production trading infrastructure.
"""

from __future__ import annotations
import numpy as np
import pandas as pd


def build_positions(
    factor_scores: pd.DataFrame,
    pct: float = 0.2,
    rebalance_freq: str = "ME",
) -> pd.DataFrame:
    """
    Returns a (dates x assets) DataFrame of portfolio WEIGHTS (can be
    negative for shorts), reindexed to every trading day via forward-fill
    between rebalance dates.
    """
    # rebalance dates = first trading day on/after each period start
    rebal_dates = factor_scores.resample(rebalance_freq).first().index
    rebal_dates = [d for d in rebal_dates if d in factor_scores.index]

    # Build weights ONLY at rebalance dates first (sparse), then reindex to
    # every trading day and ffill. Doing it this way -- rather than writing
    # zeros into a full-length frame and later trying to tell "legitimately
    # zero" apart from "no rebalance happened here" -- avoids a subtle bug:
    # naively replacing 0.0 -> NaN before ffill would also wipe out real
    # zero-weight decisions (an asset correctly dropped from the book at a
    # rebalance), letting a STALE prior position leak forward instead of
    # actually going flat.
    rebal_rows = {}
    for d in rebal_dates:
        scores = factor_scores.loc[d].dropna()
        if len(scores) < 10:
            continue
        n_leg = max(1, int(len(scores) * pct))
        ranked = scores.sort_values(ascending=False)
        longs = ranked.index[:n_leg]
        shorts = ranked.index[-n_leg:]
        w = pd.Series(0.0, index=factor_scores.columns)
        w[longs] = 0.5 / n_leg
        w[shorts] = -0.5 / n_leg
        rebal_rows[d] = w

    if not rebal_rows:
        return pd.DataFrame(0.0, index=factor_scores.index, columns=factor_scores.columns)

    sparse = pd.DataFrame(rebal_rows).T  # index = rebalance dates only
    weights = sparse.reindex(factor_scores.index)  # NaN on all non-rebalance days
    weights = weights.ffill().fillna(0.0)
    return weights


def run_backtest(
    prices: pd.DataFrame,
    factor_scores: pd.DataFrame,
    pct: float = 0.2,
    rebalance_freq: str = "ME",
    cost_bps: float = 5.0,
) -> dict:
    """
    Simulates the strategy and returns a dict with:
      - 'returns': daily net portfolio return series
      - 'gross_returns': daily return before costs
      - 'weights': the weight panel used
      - 'turnover': daily turnover series
    """
    weights = build_positions(factor_scores, pct=pct, rebalance_freq=rebalance_freq)
    asset_returns = prices.pct_change().fillna(0.0)

    # returns realized using YESTERDAY's weights against TODAY's return
    # (no look-ahead: you decide weights at close of day t, earn the
    # return from t to t+1)
    lagged_weights = weights.shift(1).fillna(0.0)
    gross_returns = (lagged_weights * asset_returns).sum(axis=1)

    turnover = (weights - weights.shift(1)).abs().sum(axis=1).fillna(0.0)
    costs = turnover * (cost_bps / 10_000.0)
    net_returns = gross_returns - costs

    return {
        "returns": net_returns,
        "gross_returns": gross_returns,
        "weights": weights,
        "turnover": turnover,
    }
