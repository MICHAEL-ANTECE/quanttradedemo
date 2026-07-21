# Multi-Factor Long/Short Backtesting Framework

A modular, market-neutral equity factor backtesting engine built in Python.
Implements a cross-sectional momentum / low-volatility / short-term-reversal
composite factor, a dollar-neutral long/short portfolio construction process,
and a standard suite of risk-adjusted performance metrics.

Built as a research/portfolio project to demonstrate factor construction,
backtest engineering, and quantitative performance evaluation.

## Why this project exists

Most "toy" backtests online skip the details that actually matter in
practice: avoiding look-ahead bias, handling stale positions correctly
between rebalances, isolating factor return from market beta, and
accounting for transaction costs. This repo is deliberately built to get
those details right and to make the mechanics auditable — every step is
in a small, single-purpose module with tests around the parts most likely
to silently break.

## Methodology

1. **Universe & data** (`src/data.py`) — a pluggable data layer. Ships with
   a synthetic multi-asset price generator (fat-tailed Student-t
   innovations, per-asset beta to a common market factor, persistent
   idiosyncratic drift) so the pipeline runs with zero API keys. Swap in
   real OHLCV data by pointing `load_prices()` at a CSV or wiring up
   `yfinance` — nothing downstream changes.

2. **Factor construction** (`src/factors.py`) — three canonical
   cross-sectional factors, each z-scored across the universe on every date:
   - **Momentum (12-1)**: trailing 12-month return, skipping the most
     recent month (Jegadeesh & Titman formulation, avoids short-term
     reversal contamination)
   - **Low volatility**: negative trailing realized volatility
   - **Short-term reversal**: negative 5-day return
   
   Combined into a weighted composite score.

3. **Portfolio construction & backtest** (`src/backtest.py`) — on each
   rebalance date, ranks the universe by composite score, goes long the
   top quintile / short the bottom quintile, equal-weighted within each
   leg and **dollar-neutral** (zero net market exposure by construction).
   Positions are held between rebalances using **lagged weights** — the
   day-*t* return is earned using weights decided at the close of day
   *t-1*, so there is no look-ahead. Turnover is costed at a configurable
   bps-per-unit-turnover assumption.

4. **Performance evaluation** (`src/metrics.py`) — annualized return/vol,
   Sharpe, Sortino, max drawdown, Calmar ratio, hit rate.

## Sample results (synthetic universe, 50 names, 2019–2023, monthly rebalance)

| Metric | Value |
|---|---|
| Annualized Return | 3.2% |
| Annualized Volatility | 9.8% |
| Sharpe Ratio | 0.37 |
| Sortino Ratio | 0.62 |
| Max Drawdown | -13.5% |
| Calmar Ratio | 0.24 |
| Hit Rate | 50.7% |

*(Numbers will differ slightly on synthetic data across seeds/runs — the
point of this repo is the framework, not a specific edge on simulated
data. Swap in real prices to get results that mean something.)*

![Equity Curve](output/equity_curve.png)

## Project structure

```
factor-backtest/
├── main.py                 # end-to-end demo script
├── src/
│   ├── data.py              # data loading (synthetic generator + real-data interface)
│   ├── factors.py           # cross-sectional factor construction
│   ├── backtest.py          # position sizing + simulation loop
│   └── metrics.py           # performance/risk metrics
├── tests/
│   └── test_pipeline.py     # pytest suite: no-lookahead, dollar-neutrality, metric sanity checks
├── output/                  # generated plots + summary (created by main.py)
└── requirements.txt
```

## Running it

```bash
pip install -r requirements.txt
python main.py       # runs the full pipeline, writes plots/summary to output/
pytest tests/ -v     # runs the test suite
```

## Known limitations (by design, for a research-stage project)

- Synthetic data only ships by default — conclusions about "the factor
  works" only mean something once real price history is substituted in.
- No borrow-cost, margin, or capacity modeling for the short leg.
- Transaction costs are a flat bps-per-turnover assumption, not a market-impact model.
- Rebalancing is calendar-based (monthly), not signal-triggered.

## Possible extensions

- Swap in real data via `yfinance` or a vendor feed and re-run on live history.
- Add a fourth factor (e.g., earnings quality / accruals) and check
  marginal Sharpe contribution.
- Sector/industry-neutral construction (currently neutral only in dollar terms, not sector exposure).
- Walk-forward parameter selection instead of fixed lookback windows.
