"""
data.py
-------
Data access layer for the factor backtesting framework.

Design intent: keep the rest of the pipeline (factors, backtest, metrics)
completely agnostic to WHERE price data comes from. Swap `load_prices()`'s
implementation to point at a real source (yfinance, a broker API, a
parquet dump from your data vendor) without touching anything downstream.

For portability (this repo should run with `pip install -r requirements.txt`
and no API keys), `generate_synthetic_universe()` creates a multi-asset
panel of daily prices with realistic properties:
  - cross-sectional correlation (assets move together with the market)
  - individual idiosyncratic drift/vol per asset (so factors have signal)
  - fat-tailed daily returns (Student-t innovations, not pure Gaussian)

Replace this with real OHLCV data before drawing real conclusions --
synthetic data is only meant to prove the pipeline works end to end.
"""

from __future__ import annotations
import numpy as np
import pandas as pd


def generate_synthetic_universe(
    n_assets: int = 50,
    n_days: int = 1260,          # ~5 years of trading days
    start: str = "2019-01-02",
    market_vol: float = 0.011,
    idio_vol_range: tuple[float, float] = (0.012, 0.030),
    seed: int = 42,
) -> pd.DataFrame:
    """
    Returns a (n_days x n_assets) DataFrame of adjusted close prices.

    Each asset's daily return = beta_i * market_return + idio_return_i
    where beta_i is drawn per asset, and idio drift/vol vary per asset so
    that momentum/value-style factors carry genuine (if noisy) signal.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=n_days)
    tickers = [f"SIM{i:03d}" for i in range(n_assets)]

    # Market factor: fat-tailed daily returns via Student-t (df=5)
    market_ret = rng.standard_t(df=5, size=n_days) * market_vol

    betas = rng.uniform(0.5, 1.5, size=n_assets)
    idio_vols = rng.uniform(*idio_vol_range, size=n_assets)
    # small persistent per-asset drift so some names are structurally
    # stronger/weaker performers -- this is what a "value" or quality
    # factor should partially pick up on
    idio_drift = rng.normal(0.0002, 0.0004, size=n_assets)

    returns = np.zeros((n_days, n_assets))
    for i in range(n_assets):
        idio = rng.standard_t(df=6, size=n_days) * idio_vols[i] + idio_drift[i]
        returns[:, i] = betas[i] * market_ret + idio

    prices = 100 * np.exp(np.cumsum(returns, axis=0))
    df = pd.DataFrame(prices, index=dates, columns=tickers)
    return df


def load_prices(source: str = "synthetic", **kwargs) -> pd.DataFrame:
    """
    Single entry point the rest of the codebase calls.

    source="synthetic" -> generate_synthetic_universe(**kwargs)
    source="csv"        -> kwargs must include path=..., pd.read_csv(index_col=0, parse_dates=True)
    source="yfinance"   -> placeholder; wire up `yfinance.download(tickers, start, end)["Adj Close"]`
                           here once you have network access / API keys.
    """
    if source == "synthetic":
        return generate_synthetic_universe(**kwargs)
    elif source == "csv":
        path = kwargs["path"]
        return pd.read_csv(path, index_col=0, parse_dates=True)
    elif source == "yfinance":
        raise NotImplementedError(
            "Wire this up with: import yfinance as yf; "
            "yf.download(tickers, start=start, end=end)['Adj Close']"
        )
    else:
        raise ValueError(f"Unknown source: {source}")
