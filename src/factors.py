"""
factors.py
----------
Cross-sectional factor construction.

Each function takes a (dates x assets) price panel and returns a
(dates x assets) panel of factor SCORES, aligned to the same index/columns
as the input. Scores are cross-sectionally z-scored so that they can be
combined into a composite signal on a comparable scale.

Implemented factors:
  - momentum:        12-1 month total return (classic Jegadeesh-Titman
                      formulation: trailing 12mo return, skipping the most
                      recent month to avoid short-term reversal effects)
  - low_volatility:   negative of trailing realized volatility (the
                      "betting against beta" / low-vol anomaly)
  - mean_reversion:   negative of the most recent 5-day return (short-term
                      reversal)

These are combined into a single composite score in `composite_factor()`,
with configurable weights.
"""

from __future__ import annotations
import numpy as np
import pandas as pd


def _zscore_cross_sectionally(panel: pd.DataFrame) -> pd.DataFrame:
    """Z-score each ROW (i.e. across assets, on each date) independently."""
    mu = panel.mean(axis=1)
    sd = panel.std(axis=1).replace(0, np.nan)
    return panel.sub(mu, axis=0).div(sd, axis=0)


def momentum_12_1(prices: pd.DataFrame, lookback: int = 252, skip: int = 21) -> pd.DataFrame:
    """12-month return skipping the most recent month (trading days)."""
    long_ret = prices.shift(skip) / prices.shift(lookback) - 1.0
    return _zscore_cross_sectionally(long_ret)


def low_volatility(prices: pd.DataFrame, window: int = 63) -> pd.DataFrame:
    """Negative trailing realized vol -> higher score = lower risk."""
    rets = prices.pct_change()
    vol = rets.rolling(window).std()
    return _zscore_cross_sectionally(-vol)


def short_term_reversal(prices: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """Negative trailing 5-day return -> bet against short-term overreaction."""
    ret = prices.pct_change(window)
    return _zscore_cross_sectionally(-ret)


def composite_factor(
    prices: pd.DataFrame,
    weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """
    Combine individual factors into one composite score panel.
    weights defaults to an equal blend of momentum, low-vol, and reversal.
    """
    weights = weights or {"momentum": 0.5, "low_vol": 0.3, "reversal": 0.2}

    components = {
        "momentum": momentum_12_1(prices),
        "low_vol": low_volatility(prices),
        "reversal": short_term_reversal(prices),
    }

    composite = None
    for name, w in weights.items():
        panel = components[name]
        composite = panel * w if composite is None else composite + panel * w
    return composite
