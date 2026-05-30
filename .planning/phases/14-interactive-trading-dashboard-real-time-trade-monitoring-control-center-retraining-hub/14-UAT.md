---
status: complete
phase: 14-interactive-trading-dashboard-real-time-trade-monitoring-control-center-retraining-hub
source: [14-01-PLAN.md]
started: 2026-05-30T18:00:00Z
updated: 2026-05-30T18:00:00Z
---

## Current Test

[testing complete]

## Tests

### 1. Cold Start Smoke Test
expected: |
  Start the dashboard server from scratch (`uvicorn dashboard.server:app --port 8000`). Server boots without errors. Navigate to `http://localhost:8000` and the page loads successfully with live data.
result: pass

### 2. Live position visible
expected: |
  When a runner has `active_position.json`, the symbol card shows direction, PnL, TP/SL bar within 3 seconds of page load.
result: pass

### 3. Real-time PnL update
expected: |
  PnL % on the symbol cards updates every ≤ 3 seconds via WebSocket without requiring a page refresh.
result: pass

### 4. Start/Stop runner
expected: |
  Clicking Start on a STOPPED symbol spawns a new runner process; clicking Stop sends SIGTERM and the badge changes to STOPPED within 5 seconds.
result: pass

### 5. Retrain trigger
expected: |
  Clicking "Retrain Meta-King" starts the training script. Stdout lines appear in the "Training" log tab at the bottom.
result: pass

### 6. Training progress
expected: |
  The training progress bar fills and elapsed time updates when log lines matching fold/epoch patterns are detected during a training run.
result: pass

### 7. Trade history loads
expected: |
  All trades from the monthly CSVs appear in the 'Recent Trades' table.
result: pass

### 8. Equity curve
expected: |
  The cumulative PnL chart renders lines for each active symbol, loaded from historical trades.
result: pass

### 9. Log tabs
expected: |
  Switching between BTC/ETH/SOL/Training tabs shows the correct stdout streams with color-coded lines.
result: pass

### 10. WebSocket reconnect
expected: |
  Killing and restarting the uvicorn server causes the frontend to reconnect automatically (status dot turns red, amber, then green).
result: pass

## Summary

total: 10
passed: 10
issues: 0
pending: 0
skipped: 0
blocked: 0

## Gaps

