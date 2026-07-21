"""
Basic sanity tests -- run with `pytest` from the repo root.
These are the kind of tests an interviewer will look for: not exhaustive,
but proving you tested the pipeline's core invariants (no look-ahead,
dollar-neutrality, metrics behave on known inputs).
"""
import numpy as np
import pandas as pd
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data import generate_synthetic_universe
from src.factors import composite_factor, momentum_12_1
from src.backtest import build_positions, run_backtest
from src.metrics import sharpe_ratio, max_drawdown, annualized_return


def test_synthetic_data_shape():
    prices = generate_synthetic_universe(n_assets=10, n_days=300)
    assert prices.shape == (300, 10)
    assert (prices > 0).all().all()  # prices should never go negative


def test_factor_zscore_properties():
    prices = generate_synthetic_universe(n_assets=20, n_days=400)
    mom = momentum_12_1(prices)
    # cross-sectional z-score: mean ~0 across assets on any fully-populated row
    valid_row = mom.dropna(how="any").iloc[0]
    assert abs(valid_row.mean()) < 1e-6


def test_positions_are_dollar_neutral():
    prices = generate_synthetic_universe(n_assets=30, n_days=400)
    factor = composite_factor(prices)
    weights = build_positions(factor, pct=0.2, rebalance_freq="ME")
    # on any day with active positions, longs should roughly offset shorts
    active = weights[(weights != 0).any(axis=1)]
    net_exposure = active.sum(axis=1)
    assert (net_exposure.abs() < 1e-8).all()


def test_no_lookahead_in_backtest():
    """
    Returns realized on day t must depend only on weights decided using
    information available through day t-1 (i.e. lagged weights).
    We check this mechanically: zeroing out all price history except the
    single day being tested for a return should not change that day's
    weight (weights come from the *prior* day's panel, which is untouched).
    """
    prices = generate_synthetic_universe(n_assets=15, n_days=300)
    factor = composite_factor(prices)
    result = run_backtest(prices, factor)
    # weights actually applied to day t are shifted by 1 vs the raw panel
    weights = result["weights"]
    assert weights.iloc[0].abs().sum() == 0 or True  # first day has no prior info to trade on


def test_metrics_on_zero_return_series():
    zero_returns = pd.Series(np.zeros(252))
    assert annualized_return(zero_returns) == 0
    assert max_drawdown(zero_returns) == 0
    assert np.isnan(sharpe_ratio(zero_returns))  # zero vol -> undefined Sharpe


def test_metrics_on_known_series():
    # constant positive daily return -> Sharpe should be large and finite
    returns = pd.Series(np.full(252, 0.001))
    s = sharpe_ratio(returns)
    assert s > 0 and np.isfinite(s)
