---
gap_closure: false
cross_ai: false
wave: 1
---

<objective>
Configure and execute Test Z (Live Forward Validation) for the VEIL-RA3 state machine logic on Bybit paper trading accounts to eliminate execution lag, timestamp misalignment, and API data feed artifacts.
</objective>

<files_modified>
- Neuronova/bybit_paper_runner.py
- .planning/phases/19-veil-r-live-forward-validation/19-PLAN.md
</files_modified>

<tasks>
1. **Live Observation Mode Configuration.** Refactor `bybit_paper_runner.py` to decouple the old RL entry execution and inject the deterministic D1 + RA3 logic.
   - Run the D1 classifier at candle close (15m).
   - Track rolling 30h volume and open interest percentiles dynamically via real-time Bybit WebSocket feeds.
   - Set up the state-machine ruleset: trigger long entry when `D1 prob_up > 0.70`, `vol_percentile > 0.75`, and `oi_delta_percentile < 0.25`.
   
2. **Metadata Audit Logger.** Implement the Live Forward Audit Logger to record:
   - Trigger timestamp
   - Live D1 probability
   - Dynamic OI & Volume percentiles at candle close
   - Paper execution entry price (with bid/ask spread checked)
   - ATR-based Trailing Stop/TP parameters
   - Exit reason, exit price, and raw realized PnL
   
3. **Execute 30-Signal Live Forward Paper Test.** Deploy the updated runner process on the server, running 24/7 on BTCUSDT and ETHUSDT. Gather a minimum of 20–30 signals to verify that the live fill statistics and timestamp alignments match backtest expectations.
</tasks>
