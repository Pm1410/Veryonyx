# Phase 4: Walk-Forward Validation & Backtest Calibration - Plan

**Wave 1: Build Walk-Forward Diagnostic**
- Create `Neuronova/diagnostics/walkforward_validate.py`.
- It will load `BTCUSDT` features and labels.
- Implement a TimeSeriesSplit equivalent to 12-month train, 3-month test.
- Train an LGBM model on each window and concatenate the predictions.
- Compare Walk-Forward accuracy to a standard Purged K-Fold accuracy.

**Wave 2: Friction Calibration Documentation**
- Output the friction calibration constants and verify them via `run_phase4_backtest.sh`.

**Verification**
- The WalkForward diagnostic successfully outputs a delta metric (e.g. `Gap: 1.2%`).
