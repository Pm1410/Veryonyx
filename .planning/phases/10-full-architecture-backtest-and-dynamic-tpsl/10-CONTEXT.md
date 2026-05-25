# Phase 10: Full Architecture Backtest and Dynamic TPSL - Context

**Gathered:** 2026-05-25
**Status:** Ready for planning

<domain>
## Phase Boundary

Implement the complete architecture backtest (validating the 10 specialists -> RegimeRouter -> Meta-King -> TrailingExitManager pipeline) and integrate a 4-layer dynamic TP/SL optimization framework to replace static exit percentages.
</domain>

<decisions>
## Implementation Decisions

### Backtest Approach
- **D-01:** Adopt Approach A (Offline Backtest) first. Run validation purely on the held-out 10% slice using pre-generated OOF predictions. Only proceed to Approach B (full walk-forward retraining) if Approach A meets performance targets (Profit Factor > 1.4, Max Drawdown < 25%).

### Dynamic TP/SL Framework
- **D-02:** Implement a 4-layer framework: Layer 1 (ATR baseline scaling with regimes), Layer 2 (Structure-based adjustment using support/resistance and swing levels), Layer 3 (R:R enforcement gate with a strict minimum of 2.0 after fees), and Layer 4 (Sweep optimization via walk-forward grid search).

### Execution and Exits
- **D-03:** In TrailingExitManager, re-calculate dynamic TP/SL on every candle based on ATR, price structure, and regime. Remove static 1.5% TP and 0.5% SL rules entirely.

### Evaluation Metrics
- **D-04:** Extend `analyze_trades` to report detailed metrics beyond generic PnL: Win Rate, Profit Factor, Max Drawdown, Avg Winner/Loser, R:R achieved, Exit reason breakdown, Regime breakdown, and Confidence bracket analysis.

### the agent's Discretion
- Code architecture and precise location of the new `full_architecture_backtest.py` script.
- Exact pandas operations for generating the breakdown dataframes.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Source Files
- `Neuronova/backtest/walk_forward_backtest.py` — [Current flawed backtest to be fixed/replaced]
- `Neuronova/backtest/backtest_trailing_manager.py` — [Current exit logic to be refactored]

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `RegimeRouter` and `Meta-King` models: Available for loading and inference in the offline backtest.
- Current trailing exit logic: The core structure of checking un-realized PnL can be adapted for the dynamic TP/SL logic.

### Established Patterns
- Model pipelines process OHLCV data to generate features like `atr_14_15m`, `pivot_highs`, `pivot_lows`, `support_levels`, `resistance_levels`. These must be utilized for Layer 2 TP/SL.

### Integration Points
- `full_architecture_backtest.py` will integrate pre-trained models (`meta_king.joblib`, `regime_router.pkl`) and process `labeled.parquet` + specialist OOFs to simulate trades.

</code_context>

<specifics>
## Specific Ideas

- The user specifically requested a 4-layer approach for TP/SL to avoid being stopped out on noise (Crab: 1.2x SL / 2.5x TP, Trending: 1.5x SL / 3.5x TP, Explosive: 2.0x SL / 4.0x TP).
- Must enforce `min_rr=2.0` (Layer 3) after round-trip fees (0.00075 per side) to filter marginal trades.
- Walk-forward script assertions should not crash the run on the first failed window; log failure and continue instead.

</specifics>

<deferred>
## Deferred Ideas

None — discussion stayed within phase scope.
</deferred>

---

*Phase: 10-Full Architecture Backtest and Dynamic TPSL*
*Context gathered: 2026-05-25*
