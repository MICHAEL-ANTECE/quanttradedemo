"""
metrics.py
----------
Standard performance/risk metrics for an interview-ready writeup.
All functions take a daily return series (pd.Series) and assume 252
trading days/year unless stated otherwise.
"""

from __future__ import annotations
import numpy as np
import pandas as pd


TRADING_DAYS = 252


def annualized_return(returns: pd.Series) -> float:
    cum = (1 + returns).prod()
    n_years = len(returns) / TRADING_DAYS
    return cum ** (1 / n_years) - 1


def annualized_vol(returns: pd.Series) -> float:
    return returns.std() * np.sqrt(TRADING_DAYS)


def sharpe_ratio(returns: pd.Series, rf: float = 0.0) -> float:
    excess = returns - rf / TRADING_DAYS
    vol = excess.std()
    if vol == 0 or np.isnan(vol):
        return np.nan
    return (excess.mean() / vol) * np.sqrt(TRADING_DAYS)


def sortino_ratio(returns: pd.Series, rf: float = 0.0) -> float:
    excess = returns - rf / TRADING_DAYS
    downside = excess[excess < 0]
    dd_vol = downside.std()
    if dd_vol == 0 or np.isnan(dd_vol):
        return np.nan
    return (excess.mean() / dd_vol) * np.sqrt(TRADING_DAYS)


def max_drawdown(returns: pd.Series) -> float:
    cum = (1 + returns).cumprod()
    running_max = cum.cummax()
    drawdown = cum / running_max - 1
    return drawdown.min()


def calmar_ratio(returns: pd.Series) -> float:
    mdd = max_drawdown(returns)
    if mdd == 0:
        return np.nan
    return annualized_return(returns) / abs(mdd)


def hit_rate(returns: pd.Series) -> float:
    """Fraction of days with positive return."""
    nonzero = returns[returns != 0]
    if len(nonzero) == 0:
        return np.nan
    return (nonzero > 0).mean()


def summary_table(returns: pd.Series) -> pd.Series:
    """One-line-per-metric summary, ready to print or drop into a README/report."""
    return pd.Series({
        "Annualized Return": annualized_return(returns),
        "Annualized Volatility": annualized_vol(returns),
        "Sharpe Ratio": sharpe_ratio(returns),
        "Sortino Ratio": sortino_ratio(returns),
        "Max Drawdown": max_drawdown(returns),
        "Calmar Ratio": calmar_ratio(returns),
        "Hit Rate": hit_rate(returns),
    })
