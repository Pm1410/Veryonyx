---
status: complete
phase: 01-label-backtest-alignment-diagnostic-infrastructure
source: [01-SUMMARY.md]
started: 2026-07-11T20:47:00Z
updated: 2026-07-11T20:47:00Z
---

## Current Test

[testing complete]

## Tests

### 1. Diagnostic Script Output
expected: Run `python3 diagnostics/signal_quality_report.py`. The script should execute without errors and output the OOF accuracy, label distribution, confusion matrix, and directional precision for available models.
result: pass

### 2. Backtester Calibration Constraints
expected: Inspect `Neuronova/backtest/backtest_king.py` or run a test backtest. It should use `TAKE_PROFIT=0.020`, `STOP_LOSS=0.010`, and `FEE=0.0006`.
result: pass

## Summary

total: 2
passed: 2
issues: 0
pending: 0
skipped: 0

## Gaps

