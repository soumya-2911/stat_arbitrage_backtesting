
"""
stat_arb_backtest.py
Self-contained statistical arbitrage (pairs trading) backtest script.

Features:
- Load data from CSV or (optionally) yfinance if available
- Identify cointegrated pairs using statsmodels if available, with a fallback heuristic
- Compute spread, z-score, generate entry/exit signals
- Backtest a simple mean-reversion pairs strategy with PnL, Sharpe, and max drawdown
- Example synthetic dataset run (no internet required)

Usage:
    - Run as a script to execute the synthetic demo:
        python stat_arb_backtest.py
    - Or import functions into a notebook for experimentation.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import pickle, os

# Try to import statsmodels (optional). If unavailable, code falls back gracefully.
try:
    import statsmodels.api as sm
    from statsmodels.tsa.stattools import coint, adfuller
    STATS_MODELS_AVAILABLE = True
except Exception:
    STATS_MODELS_AVAILABLE = False

def save_script_copy(dest_path):
    """Save a copy of this script to dest_path (helpful for packaging)."""
    try:
        src = Path(__file__).read_text()
    except Exception:
        src = "(source not available at runtime)"
    Path(dest_path).write_text(src)

def load_csv_prices(csv_path):
    """Load adjusted close prices from a CSV with Date index and ticker columns."""
    df = pd.read_csv(csv_path, parse_dates=True, index_col=0)
    return df.sort_index()

def generate_synthetic_cointegrated_pair(n=1250, seed=42):
    """Generate a synthetic cointegrated pair:
    x is a random walk, y = beta * x + stationary noise (so spread is stationary).
    Returns a DataFrame with two columns: X and Y.
    """
    rng = np.random.default_rng(seed)
    # Random walk for X
    steps = rng.normal(loc=0.0, scale=1.0, size=n)
    x = np.cumsum(steps)
    beta = 2.0
    # stationary noise
    eps = rng.normal(loc=0.0, scale=1.0, size=n)
    y = beta * x + eps
    dates = pd.date_range(end=pd.Timestamp.today(), periods=n, freq='B')  # business days
    df = pd.DataFrame({'X': x, 'Y': y}, index=dates)
    return df, beta

def estimate_beta_ols(y, x):
    """Estimate beta using OLS (y = alpha + beta * x). Returns beta and residuals."""
    X = np.vstack([np.ones(len(x)), x]).T
    params, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    alpha, beta = params[0], params[1]
    resid = y - (alpha + beta * x)
    return alpha, beta, resid

def compute_zscore(series, window=60):
    """Compute rolling z-score of a series (demeaned and scaled by rolling std)."""
    rolling_mean = series.rolling(window=window, min_periods=20).mean()
    rolling_std = series.rolling(window=window, min_periods=20).std()
    z = (series - rolling_mean) / rolling_std
    return z

def generate_signals(zscore, entry_z=2.0, exit_z=0.5):
    """Generate long/short signals from z-score series.
    Returns a DataFrame with columns: 'signal' (1 long, -1 short, 0 flat), 'position' (holding).
    """
    signals = pd.Series(0, index=zscore.index)
    position = 0
    for t in range(len(zscore)):
        z = zscore.iloc[t]
        if position == 0:
            if z > entry_z:
                position = -1  # short spread => short Y (overvalued), long X
            elif z < -entry_z:
                position = 1   # long spread => long Y, short X
        else:
            if abs(z) < exit_z:
                position = 0
        signals.iloc[t] = position
    return signals

def backtest_pair(prices, alpha, beta, signals, capital_per_trade=10000):
    """Backtest a two-asset pair with given alpha/beta and discrete signals.
    - prices: DataFrame with columns ['X','Y'] of prices (or synthetic values)
    - signals: Series aligned with prices with values -1,0,1 (position on the spread)
    - capital_per_trade: notional used per opened position
    Returns a DataFrame with daily PnL and cumulative performance.
    """
    df = prices.copy().loc[signals.index]
    # Compute theoretical spread-based position sizes:
    # For a unit 'position' in spread: hold +1 unit of Y and -beta units of X (or vice versa depending on sign).
    # We'll size positions so that the notional exposure on long and short legs is approx capital_per_trade.
    px_X = df['X']
    px_Y = df['Y']

    pos_X = pd.Series(0.0, index=df.index)
    pos_Y = pd.Series(0.0, index=df.index)
    entry_price_X = None
    entry_price_Y = None

    current_pos = 0
    for t in range(len(df)):
        date = df.index[t]
        signal = signals.iloc[t]
        # If new position opened
        if t == 0:
            prev_signal = 0
        else:
            prev_signal = signals.iloc[t-1]
        if signal != prev_signal:
            # reopen/close positions according to signal
            current_pos = signal
            if current_pos == 0:
                pos_X.iloc[t] = 0.0
                pos_Y.iloc[t] = 0.0
            elif current_pos == 1:
                # Long spread => long Y, short beta*X
                # Notional allocation: split capital equally across legs by price
                qty_Y = (capital_per_trade/2) / px_Y.iloc[t]
                qty_X = -(capital_per_trade/2) / px_X.iloc[t] * beta
                pos_Y.iloc[t] = qty_Y
                pos_X.iloc[t] = qty_X
            elif current_pos == -1:
                # Short spread => short Y, long beta*X
                qty_Y = -(capital_per_trade/2) / px_Y.iloc[t]
                qty_X = (capital_per_trade/2) / px_X.iloc[t] * beta
                pos_Y.iloc[t] = qty_Y
                pos_X.iloc[t] = qty_X
        else:
            # carry forward previous positions
            if t > 0:
                pos_X.iloc[t] = pos_X.iloc[t-1]
                pos_Y.iloc[t] = pos_Y.iloc[t-1]
            else:
                pos_X.iloc[t] = 0.0
                pos_Y.iloc[t] = 0.0

    # Compute daily portfolio value and PnL
    value_X = pos_X * px_X
    value_Y = pos_Y * px_Y
    portfolio_value = value_X + value_Y
    daily_pnl = portfolio_value.diff().fillna(0.0)
    returns = daily_pnl / (capital_per_trade + 1e-9)  # normalize by trade capital
    cumulative_pnl = daily_pnl.cumsum()

    result = pd.DataFrame({
        'px_X': px_X, 'px_Y': px_Y,
        'pos_X': pos_X, 'pos_Y': pos_Y,
        'value_X': value_X, 'value_Y': value_Y,
        'portfolio_value': portfolio_value,
        'daily_pnl': daily_pnl,
        'returns': returns,
        'cumulative_pnl': cumulative_pnl,
        'signal': signals
    })

    return result

def performance_metrics(returns):
    """Compute basic performance metrics from returns series (daily returns normalized to capital_per_trade):
    - annualized Sharpe (assumes 252 trading days)
    - total return (sum of returns)
    - max drawdown on cumulative returns
    """
    if len(returns) < 2 or np.all(np.isclose(returns, 0)):
        return {'sharpe': 0.0, 'total_return': 0.0, 'max_drawdown': 0.0}
    daily_mean = np.nanmean(returns)
    daily_std = np.nanstd(returns)
    sharpe = 0.0
    if daily_std > 0:
        sharpe = daily_mean / daily_std * np.sqrt(252)
    cum = np.nancumsum(returns)
    peak = np.maximum.accumulate(cum)
    drawdown = peak - cum
    max_dd = np.nanmax(drawdown)
    return {'sharpe': float(sharpe), 'total_return': float(np.nansum(returns)), 'max_drawdown': float(max_dd)}

def find_cointegrated_pairs(prices, pvalue_threshold=0.05):
    """Find cointegrated pairs using statsmodels.coint if available.
    Returns list of (i,j,pvalue) tuples. If statsmodels isn't available, uses correlation heuristic."""
    tickers = prices.columns.tolist()
    pairs = []
    if STATS_MODELS_AVAILABLE:
        for i in range(len(tickers)):
            for j in range(i+1, len(tickers)):
                s1 = prices.iloc[:, i]
                s2 = prices.iloc[:, j]
                try:
                    score, pvalue, _ = coint(s1, s2)
                except Exception:
                    pvalue = 1.0
                if pvalue < pvalue_threshold:
                    pairs.append((tickers[i], tickers[j], float(pvalue)))
    else:
        # fallback: select highly correlated pairs (not rigorous cointegration test)
        corr = prices.corr().abs()
        tickers = prices.columns
        for i in range(len(tickers)):
            for j in range(i+1, len(tickers)):
                if corr.iloc[i,j] > 0.90:
                    pairs.append((tickers[i], tickers[j], float(corr.iloc[i,j])))
    return pairs

def run_pipeline_on_prices(prices, pair, lookback_z=60, entry_z=2.0, exit_z=0.5, capital=10000):
    a, b = pair
    series_x = prices[a]
    series_y = prices[b]
    # Estimate beta via OLS on expanding window (here we do a single estimation for simplicity)
    alpha, beta, resid = estimate_beta_ols(series_y.values, series_x.values)
    spread = series_y - (alpha + beta * series_x)
    z = compute_zscore(spread, window=lookback_z)
    signals = generate_signals(z, entry_z=entry_z, exit_z=exit_z)
    result = backtest_pair(prices[[a,b]].rename(columns={a:'X', b:'Y'}), alpha, beta, signals, capital_per_trade=capital)
    metrics = performance_metrics(result['returns'].values)
    return {'alpha': alpha, 'beta': beta, 'result': result, 'metrics': metrics, 'zscore': z}

def demo_synthetic_run():
    """Run the full pipeline on a synthetic cointegrated pair and print results."""
    prices, true_beta = generate_synthetic_cointegrated_pair(n=1250, seed=123)
    # Rename columns to tickers for compatibility with pipeline
    prices = prices.rename(columns={'X':'SYN_X','Y':'SYN_Y'})
    pairs = find_cointegrated_pairs(prices)
    # If statsmodels unavailable, find_cointegrated_pairs may return empty; force the synthetic pair
    if len(pairs) == 0:
        pairs = [('SYN_X','SYN_Y', 0.0)]

    print("Found pairs (or forced synthetic pair):", pairs[:5])
    pair = (pairs[0][0], pairs[0][1])
    res = run_pipeline_on_prices(prices, pair, lookback_z=60, entry_z=2.0, exit_z=0.5, capital=10000)
    print("Estimated beta:", res['beta'])
    print("Performance metrics:", res['metrics'])
    # Save result snapshot for inspection
    out_dir = Path('./stat_arb_outputs')
    out_dir.mkdir(parents=True, exist_ok=True)
    res['result'].to_csv(out_dir / 'synthetic_backtest_results.csv')
    # Save a pickle for later analysis
    with open(out_dir / 'synthetic_pipeline.pkl', 'wb') as f:
        pickle.dump(res, f)
        print(f"Saved CSV and pickle to {out_dir}")


if __name__ == '__main__':
    demo_synthetic_run()
