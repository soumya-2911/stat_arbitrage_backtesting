# Statistical Arbitrage (Pairs Trading) Backtesting

## Overview
This project implements and backtests a **statistical arbitrage strategy** (pairs trading) using Python.  
It identifies cointegrated stock pairs, builds a mean-reversion trading strategy on the spread, and evaluates performance through backtesting.

---

## Objectives
- Download and preprocess stock price data.
- Identify cointegrated stock pairs using the Engle-Granger method.
- Develop a mean-reversion based trading strategy using z-scores of price spreads.
- Backtest the strategy with entry/exit rules, capital allocation, and daily PnL tracking.
- Evaluate results with Sharpe Ratio, Max Drawdown, and Total Return.

---

## Tools & Libraries
- Python
- **yfinance** (data download)
- **pandas**, **numpy** (data handling)
- **statsmodels** (cointegration test, regression)
- **matplotlib** (visualization)

---

## Workflow

### 1. Data Collection
```python
import yfinance as yf
stocks = ["AAPL", "MSFT", "AMZN", "GOOGL"]
data = yf.download(stocks, start="2018-01-01", end="2023-01-01")["Adj Close"]
```

### 2. Identifying Cointegrated Pairs
```python
from statsmodels.tsa.stattools import coint
pairs = []
for i in range(len(stocks)):
    for j in range(i+1, len(stocks)):
        score, pvalue, _ = coint(data[stocks[i]], data[stocks[j]])
        if pvalue < 0.05:
            pairs.append((stocks[i], stocks[j], pvalue))
```

### 3. Strategy Design
- Calculate spread between two cointegrated stocks.
- Normalize using z-score.
- Entry rule: |Z| > 2 → enter position.
- Exit rule: |Z| < 0.5 → exit position.

### 4. Backtesting
- Allocate $10,000 capital per trade.
- Track daily PnL by holding long/short positions until exit condition.
- Compute performance metrics.

### 5. Performance Metrics
```python
Sharpe Ratio = mean(daily_returns) / std(daily_returns) * sqrt(252)
Max Drawdown = max(peak - trough)
Total Return = cumulative PnL
```

---

## Example Results (Synthetic Data)
- **True Beta:** 1.5  
- **Estimated Beta:** ≈ 1.50  
- **Sharpe Ratio:** ~0 (flat performance in synthetic demo)  
- **Max Drawdown:** Large due to aggressive sizing  
- **Total Return:** ~0 (mean-reverting spread but limited trading opportunities)

---

