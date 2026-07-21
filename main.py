"""
main.py
-------
End-to-end demo: load data -> build composite factor -> backtest ->
report performance. Run with:

    python main.py

Outputs:
    output/equity_curve.png
    output/factor_returns_by_year.png
    output/summary.txt
"""

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data import load_prices
from src.factors import composite_factor, momentum_12_1, low_volatility, short_term_reversal
from src.backtest import run_backtest
from src.metrics import summary_table, sharpe_ratio, annualized_return

OUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    print("Loading price universe...")
    prices = load_prices(source="synthetic", n_assets=50, n_days=1260)

    print("Building composite factor (momentum + low-vol + short-term reversal)...")
    factor = composite_factor(prices, weights={"momentum": 0.5, "low_vol": 0.3, "reversal": 0.2})

    print("Running backtest (top/bottom 20%, monthly rebalance, 5bps cost)...")
    result = run_backtest(prices, factor, pct=0.2, rebalance_freq="ME", cost_bps=5.0)
    returns = result["returns"]

    # trim burn-in period where factor scores are NaN (need 252d lookback)
    returns = returns[returns.index >= prices.index[260]]

    stats = summary_table(returns)
    print("\n=== Performance Summary ===")
    for k, v in stats.items():
        if "Ratio" in k:
            print(f"{k:22s}: {v:6.2f}")
        else:
            print(f"{k:22s}: {v:6.2%}")

    with open(os.path.join(OUT_DIR, "summary.txt"), "w") as f:
        f.write("Composite Factor Strategy -- Backtest Summary\n")
        f.write("=" * 48 + "\n")
        for k, v in stats.items():
            if "Ratio" in k:
                f.write(f"{k:22s}: {v:6.2f}\n")
            else:
                f.write(f"{k:22s}: {v:6.2%}\n")

    # --- Plot 1: cumulative equity curve ---
    cum = (1 + returns).cumprod()
    plt.figure(figsize=(9, 5))
    plt.plot(cum.index, cum.values, color="#1F2A44", linewidth=1.6)
    plt.title("Composite Factor Strategy -- Cumulative Return (Long/Short, Market-Neutral)")
    plt.ylabel("Growth of $1")
    plt.xlabel("Date")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "equity_curve.png"), dpi=150)
    plt.close()

    # --- Plot 2: annual returns by year ---
    annual = returns.groupby(returns.index.year).apply(lambda r: (1 + r).prod() - 1)
    plt.figure(figsize=(8, 4.5))
    colors = ["#1F2A44" if v >= 0 else "#B23A48" for v in annual.values]
    plt.bar(annual.index.astype(str), annual.values, color=colors)
    plt.title("Strategy Return by Year")
    plt.ylabel("Annual Return")
    plt.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "factor_returns_by_year.png"), dpi=150)
    plt.close()

    print(f"\nSaved outputs to {OUT_DIR}/")


if __name__ == "__main__":
    main()
