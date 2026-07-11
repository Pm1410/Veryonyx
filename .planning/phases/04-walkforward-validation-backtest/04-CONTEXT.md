# Phase 4: Walk-Forward Validation & Backtest Calibration - Context

**Goal**: Validate that single-split OOF accuracy is not severely inflated compared to a rolling walk-forward approach, and confirm friction parameter calibration.

## Implementation Decisions
- Instead of rewriting 14 deep/classical training scripts to use walk-forward natively (which breaks the unified OOF caching logic), we will create a dedicated `diagnostics/walkforward_validate.py`. This script will train a representative model (LGBM) using a 12-month train / 3-month test rolling window and compare the final aggregated walk-forward accuracy against the standard `get_purged_cv_splits` accuracy.
- If the gap is < 3%, the single-split OOF is validated.
- We already updated friction to realistic Bybit values (`FEE = 0.0006`) in Phase 1. We will log this calibration justification.

## Canonical Refs
- `Neuronova/backtest/backtest_king.py`
- `Neuronova/diagnostics/walkforward_validate.py` (New)
