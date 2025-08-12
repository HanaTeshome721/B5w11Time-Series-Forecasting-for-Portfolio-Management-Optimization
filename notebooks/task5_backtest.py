"""
Task 5: Strategy Backtesting

Usage:
    python src/task5_backtest.py                 # default: hold strategy
    python src/task5_backtest.py --mode monthly_rebalance

Outputs:
 - reports/figures/backtest_cumulative_returns.png
 - models/task5/backtest_daily_returns.csv
 - models/task5/backtest_metrics.csv
"""

import os
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

# -----------------------
# Paths & config
# -----------------------
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_financial_data.csv"
OPTIMAL_PORTFOLIO_PATH = BASE_DIR / "models" / "task4" / "optimal_portfolios.csv"
OUT_DIR = BASE_DIR / "models" / "task5"
FIG_DIR = BASE_DIR / "reports" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

ASSETS = ["TSLA", "BND", "SPY"]
BENCHMARK_WEIGHTS = np.array([0.0, 0.4, 0.6])  # [TSLA, BND, SPY] -> 60% SPY / 40% BND
TRADING_DAYS = 252

# Backtest window (as specified)
BACKTEST_START = pd.Timestamp("2024-08-01")
BACKTEST_END = pd.Timestamp("2025-07-31")

# -----------------------
# Helper functions
# -----------------------
def load_cleaned_prices(data_path=DATA_PATH):
    if not data_path.exists():
        raise FileNotFoundError(f"Cleaned data not found at {data_path}. Run Task1 first.")
    df = pd.read_csv(data_path, parse_dates=["Date"])
    # build a DataFrame with one column per ASSET and closing price values
    price_series = {}
    for t in ASSETS:
        # Prefer long-format with 'Ticker'
        if "Ticker" in df.columns:
            df_t = df[df["Ticker"] == t].copy()
            # prefer Adj Close then Close
            if "Adj Close" in df_t.columns:
                s = df_t.set_index("Date")["Adj Close"].sort_index().rename(t)
            elif "AdjClose" in df_t.columns:
                s = df_t.set_index("Date")["AdjClose"].sort_index().rename(t)
            elif "Close" in df_t.columns:
                s = df_t.set_index("Date")["Close"].sort_index().rename(t)
            else:
                raise ValueError(f"No close column found for {t} in cleaned data.")
            price_series[t] = s
        else:
            # fallback to flattened columns like 'TSLA_Close' or 'TSLA_Close' etc.
            matches = [c for c in df.columns if t in str(c) and ("Adj" in str(c) or "Close" in str(c))]
            if not matches:
                raise ValueError(f"Could not find column for {t} in cleaned data.")
            s = df.set_index("Date")[matches[0]].sort_index().rename(t)
            price_series[t] = s

    prices_df = pd.concat([price_series[a] for a in ASSETS], axis=1).dropna(how="all")
    prices_df = prices_df.sort_index().ffill().bfill()
    return prices_df

def load_optimal_weights(path=OPTIMAL_PORTFOLIO_PATH):
    if path.exists():
        df = pd.read_csv(path)
        # expect columns: Asset, Weight (or similar)
        if "Asset" in df.columns and "Weight" in df.columns:
            df = df.set_index("Asset")
            w = np.array([df.loc[a, "Weight"] if a in df.index else 0.0 for a in ASSETS], dtype=float)
            # normalize in case they don't sum to 1
            if w.sum() == 0:
                raise ValueError("Loaded weights sum to zero.")
            w = w / w.sum()
            return w
        else:
            raise ValueError("optimal_portfolios.csv missing expected columns 'Asset' and 'Weight'.")
    else:
        # fallback: use a default recommended portfolio (e.g., max-sharpe style) if file not found
        # This default is illustrative — you should run Task4 to generate a proper file.
        print(f"Warning: {path} not found. Falling back to default recommended weights.")
        default_weights = np.array([0.5, 0.25, 0.25])  # example: 50% TSLA, 25% BND, 25% SPY
        return default_weights / default_weights.sum()

def prepare_backtest_prices(prices_df, start=BACKTEST_START, end=BACKTEST_END):
    # Ensure dates exist; if requested window outside range, clip
    available_start = prices_df.index.min()
    available_end = prices_df.index.max()
    if start < available_start:
        print(f"Backtest start {start.date()} before earliest data {available_start.date()}, clipping start.")
        start = available_start
    if end > available_end:
        print(f"Backtest end {end.date()} after latest data {available_end.date()}, clipping end.")
        end = available_end
    bt_prices = prices_df.loc[start:end].dropna()
    if bt_prices.empty:
        raise ValueError("No price data available in backtest range after clipping.")
    return bt_prices

def compute_daily_returns(prices):
    return prices.pct_change().dropna()

# -----------------------
# Backtesting engines
# -----------------------
def backtest_hold_strategy(prices, weights):
    """
    Hold strategy: start with weights and hold for entire backtest (no rebalancing).
    Returns dataframe of daily portfolio returns and cumulative returns.
    """
    returns = compute_daily_returns(prices)
    # Align weights: weights correspond to columns order
    port_daily_returns = (returns * weights).sum(axis=1)
    cum_returns = (1 + port_daily_returns).cumprod() - 1
    return port_daily_returns, cum_returns

def backtest_monthly_rebalance(prices, target_weights):
    """
    Monthly rebalancing to target weights at first business day of each month.
    Assumes no transaction costs.
    Implementation:
      - at each rebalance date compute current portfolio value, rebalance to target weights.
      - do simple rebalancing (reset exposures to target weights).
    For simplicity we assume starting with $1 notional, and rebalancing instantly at market open prices (using previous close).
    """
    returns = compute_daily_returns(prices)
    dates = returns.index

    # initial capital
    capital = 1.0
    n_days = len(dates)
    port_returns = pd.Series(index=dates, dtype=float)

    # Get rebalance dates: first business day of each month in the returns index
    months = sorted(set((d.year, d.month) for d in dates))
    rebalance_dates = []
    for y, m in months:
        # find first date in returns.index with year==y and month==m
        candidate = next((d for d in dates if (d.year == y and d.month == m)), None)
        if candidate is not None:
            rebalance_dates.append(candidate)

    # Simulate
    # We'll track exposures by simply resetting daily returns to weighted sum at each day (weights constant between rebalances)
    current_weights = target_weights.copy()
    last_rebalance_idx = 0
    for i, day in enumerate(dates):
        # if day is a rebalance date, set weights to target
        if day in rebalance_dates:
            current_weights = target_weights.copy()
        port_returns.iloc[i] = (returns.loc[day] * current_weights).sum()

    cum_returns = (1 + port_returns).cumprod() - 1
    return port_returns, cum_returns

# -----------------------
# Metrics
# -----------------------
def annualized_return(cum_returns):
    # cum_returns is series cumulative (e.g., 0.1 = +10%)
    total_return = cum_returns.iloc[-1]
    # compute days
    days = cum_returns.index[-1] - cum_returns.index[0]
    years = days.days / 365.25
    if years <= 0:
        return np.nan
    return (1 + total_return) ** (1 / years) - 1

def annualized_sharpe(daily_returns, risk_free=0.0):
    # daily_returns: series of daily returns (not cumulative)
    mean_daily = daily_returns.mean()
    std_daily = daily_returns.std()
    if std_daily == 0:
        return np.nan
    sharpe = (mean_daily - (risk_free / TRADING_DAYS)) / std_daily
    # annualize
    return sharpe * np.sqrt(TRADING_DAYS)

def total_return(cum_returns):
    return cum_returns.iloc[-1]

# -----------------------
# Run backtest
# -----------------------
def run_backtest(mode="hold"):
    # Load data & weights
    prices = load_cleaned_prices()
    opt_weights = load_optimal_weights()
    bt_prices = prepare_backtest_prices(prices, start=BACKTEST_START, end=BACKTEST_END)
    # Ensure order of columns matches ASSETS
    bt_prices = bt_prices.reindex(columns=ASSETS)
    bt_prices = bt_prices.dropna()  # require all assets present for backtest

    print(f"Backtest price range: {bt_prices.index.min().date()} -> {bt_prices.index.max().date()}")
    print(f"Using recommended weights: {dict(zip(ASSETS, opt_weights))}")
    print(f"Benchmark weights (60% SPY / 40% BND): {dict(zip(ASSETS, BENCHMARK_WEIGHTS))}")

    # Strategy returns
    if mode == "hold":
        strat_daily, strat_cum = backtest_hold_strategy(bt_prices, opt_weights)
    elif mode == "monthly_rebalance":
        strat_daily, strat_cum = backtest_monthly_rebalance(bt_prices, opt_weights)
    else:
        raise ValueError("Unknown mode. Choose 'hold' or 'monthly_rebalance'.")

    # Benchmark returns: benchmark has weights only on BND and SPY (TSLA weight 0)
    bench_daily, bench_cum = backtest_hold_strategy(bt_prices, BENCHMARK_WEIGHTS)

    # Save daily returns and cumulative
    daily_df = pd.DataFrame({
        "Date": strat_daily.index,
        "Strategy_Daily_Return": strat_daily.values,
        "Strategy_CumReturn": strat_cum.values,
        "Benchmark_Daily_Return": bench_daily.values,
        "Benchmark_CumReturn": bench_cum.values
    }).set_index("Date")
    daily_out_path = OUT_DIR / "backtest_daily_returns.csv"
    daily_df.to_csv(daily_out_path)
    print(f"Saved daily backtest CSV: {daily_out_path}")

    # Metrics
    strat_ann_return = annualized_return(strat_cum)
    bench_ann_return = annualized_return(bench_cum)

    strat_sharpe = annualized_sharpe(strat_daily)
    bench_sharpe = annualized_sharpe(bench_daily)

    strat_total = total_return(strat_cum)
    bench_total = total_return(bench_cum)

    metrics = pd.DataFrame({
        "Strategy": [strat_ann_return, strat_sharpe, strat_total],
        "Benchmark": [bench_ann_return, bench_sharpe, bench_total]
    }, index=["Annualized Return", "Annualized Sharpe (rf=0)", "Total Return (period)"])
    metrics_out_path = OUT_DIR / "backtest_metrics.csv"
    metrics.to_csv(metrics_out_path)
    print(f"Saved metrics CSV: {metrics_out_path}")

    # Plot cumulative returns
    plt.figure(figsize=(12, 6))
    plt.plot(strat_cum.index, strat_cum.values, label="Strategy", linewidth=2)
    plt.plot(bench_cum.index, bench_cum.values, label="60% SPY / 40% BND (Benchmark)", linewidth=2)
    plt.axhline(0, color="black", linewidth=0.5)
    plt.xlabel("Date")
    plt.ylabel("Cumulative Return")
    plt.title(f"Backtest: Strategy vs Benchmark ({mode})\n{bt_prices.index.min().date()} -> {bt_prices.index.max().date()}")
    plt.legend()
    plt.grid(alpha=0.2)
    figpath = FIG_DIR / "backtest_cumulative_returns.png"
    plt.tight_layout()
    plt.savefig(figpath)
    plt.show()
    print(f"Saved figure: {figpath}")

    # Print summary
    print("\n--- Backtest Summary ---")
    print(metrics)
    if strat_total > bench_total:
        print("\nResult: Strategy outperformed the benchmark on total return for the period.")
    else:
        print("\nResult: Strategy did NOT outperform the benchmark on total return for the period.")
    return daily_df, metrics

# -----------------------
# CLI
# -----------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="hold", choices=["hold", "monthly_rebalance"], help="Backtest mode: hold or monthly_rebalance")
    args = parser.parse_args()
    run_backtest(mode=args.mode)
