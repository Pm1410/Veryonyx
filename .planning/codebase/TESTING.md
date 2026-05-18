---
last_mapped_commit: "unknown"
---
# Testing Practices

## Backtesting (Validation)
- The primary form of testing is rigorous historical backtesting rather than traditional unit tests.
- `backtest/` directory contains `backtest_king.py` and `sweep_king.py` for walk-forward rolling window optimization.
- The backtest engine tests real-world friction (taker fees, slippage, 8-hour funding).

## Data Integrity Validation
- Tests to ensure no data leakage occurs from specialist predictions to the Meta-King.
