# Phase 11: Paper Trading with BYBIT account - Context

**Gathered:** 2026-05-25
**Status:** Ready for planning

<domain>
## Phase Boundary

Connect the validated trading architecture to a live Bybit paper trading account. Consume real market data via CCXT, run the full consensus forecasting pipeline (Specialists -> RegimeRouter -> Meta-King -> TrailingExitManager), execute simulated trades on real-time order books using Bybit Demo Trading mode, and log comprehensive trade records to a CSV file to evaluate performance and track active circuit breakers over a 4-week validation period.
</domain>

<decisions>
## Implementation Decisions

### Signal Loop & Ingestion
- **D-01:** Implement REST polling for signal generation. Avoid WebSocket feed complexity for 15m OHLCV candle updates. Sleep until 15m candle closes, add a 10-second confirmation buffer, then fetch the closed candle via REST API.

### Exchange Integration
- **D-02:** Use the Bybit Demo Trading account mode (flag `demo: True` in CCXT client option parameters) rather than local mock simulation or sandbox testnet. This guarantees execution against live order books with real pricing using simulated assets. Ensure the loop asserts demo mode by verifying a starting balance of > $1000.

### Trade Logging & Storage
- **D-03:** Write trades directly to monthly CSV files structured per symbol under `logs/paper_trades/` (e.g., `logs/paper_trades/BTCUSDT_2026-05.csv`). Utilize the exact 14-field schema containing: `timestamp`, `symbol`, `direction`, `entry_price`, `exit_price`, `pnl_pct`, `exit_reason`, `confidence`, `regime`, `atr_at_entry`, `tp_set`, `sl_set`, `hours_held`, `backtest_expected_pnl`.

### Circuit Breakers & Watchdog
- **D-04:** Implement an active in-process daemon watchdog that tracks the trailing trade window and weekly PnL. Automatically trigger pauses if:
  - 7 consecutive stop-loss hits occur (pause for 48 hours).
  - Current week drawdown drops below -8% (pause for 72 hours).
  - Retrain model trigger hits 14 days (pause/indicate retrain).

### Backtest Expected PnL
- **D-05:** Pre-compute a regime and confidence bucket lookup table from the Phase 10 backtest results (`logs/backtest_expected_pnl_table.csv`). Group trades into confidence bins (`0.65-0.70`, `0.70-0.75`, `0.75-0.80`, `0.80+`) and cross-reference these categories at entry time to store expected PnL directly in the CSV trade log.

### the agent's Discretion
- Precise placement of variables, exact format of print logs, and handling of Bybit API credential configuration files.
</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Source Files
- `Neuronova/execution/paper_trade.py` — Existing local paper trading code
- `Neuronova/execution/execute_trade.py` — CCXT trade placement interface
- `Neuronova/execution/signal_to_order.py` — Order size computation from signals
- `Neuronova/backtest/full_architecture_backtest.py` — Backtest runner and prediction consensus generator
- `Neuronova/backtest/backtest_trailing_manager.py` — Exit managers and TP/SL configurations
</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `execute_trade.py` provides CCXT loading structures and credentials mapping.
- `full_architecture_backtest.py` includes model prediction triggers and `compute_tpsl` functions that are directly reusable for real-time inference.

### Integration Points
- Create a new execution script `Neuronova/execution/bybit_paper_runner.py` that hooks the REST polling loop into the specialist models, regime router, and Meta-King ensemble.
- Leverage the same `TrailingExitManager` structure used in backtesting for live position monitoring.
</code_context>

<specifics>
## Specific Ideas
- Must include a `verify_demo_mode` check at initialization that aborts if the exchange object does not indicate a demo setup.
- Compute the expected PnL lookup table once immediately after the backtest run and save it to `logs/backtest_expected_pnl_table.csv`.
</specifics>

<deferred>
## Deferred Ideas
- None — discussion stayed within phase scope.
</deferred>

---

*Phase: 11-Paper Trading with BYBIT account*
*Context gathered: 2026-05-25*
