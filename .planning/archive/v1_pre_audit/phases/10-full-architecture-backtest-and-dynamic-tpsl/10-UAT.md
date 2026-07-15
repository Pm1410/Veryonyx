---
status: testing
phase: 10-full-architecture-backtest-and-dynamic-tpsl
source: [walkthrough.md]
started: 2026-05-25T07:30:00Z
updated: 2026-05-25T07:30:00Z
---

## Current Test
<!-- OVERWRITE each test - shows where we are -->

number: 1
name: Run Offline Architecture Backtest
expected: |
  Running `python3 Neuronova/backtest/full_architecture_backtest.py` should start cleanly, attempt to load features, and either run the backtest or exit gracefully with a warning about missing data instead of crashing with syntax errors.
awaiting: user response

## Tests

### 1. Run Offline Architecture Backtest
expected: |
  Running `python3 Neuronova/backtest/full_architecture_backtest.py` should start cleanly, attempt to load features, and either run the backtest or exit gracefully with a warning about missing data instead of crashing with syntax errors.
result: [pending]

### 2. Run Walk-Forward Backtest
expected: |
  Running `python3 Neuronova/backtest/walk_forward_backtest.py` should not crash on the first bad window. It should log "Below target" warnings when metrics drop, and continue processing all 94 windows without throwing assertion errors.
result: [pending]

## Summary

total: 2
passed: 0
issues: 0
pending: 2
skipped: 0

## Gaps

