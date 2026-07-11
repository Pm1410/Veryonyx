# Phase 1: Label-Backtest Alignment & Diagnostic Infrastructure - Research

## Context and Goal
The goal of Phase 1 is to fix the mismatch between the labeling mechanism (what models predict) and the execution mechanism (how trades are tested). We also need to build a single diagnostic script `diagnostics/signal_quality_report.py` that exposes signal quality across all symbols and models.

## Codebase Analysis

### 1. `label_all_features.py`
Currently uses `TP_PCT = 0.010` and `SL_PCT = 0.010` but the underlying function `triple_barrier_labels` uses ATR multipliers: `tp_mult` and `sl_mult` (defaults 2.0 and 2.0).
Per the `CONTEXT.md` decision, we will adopt a **TP-favoring (2:1 R:R)** strategy. We should update the default multipliers to `tp_mult=2.0` and `sl_mult=1.0`.

### 2. `backtest_king.py`
Currently has:
- `TAKE_PROFIT = 0.015`
- `STOP_LOSS = 0.005`
- `tp_mult = 1.5`, `sl_mult = 2.0`

These need to be aligned with the 2:1 R:R from the labeler. We will update `TAKE_PROFIT = 0.020`, `STOP_LOSS = 0.010`, `tp_mult = 2.0`, `sl_mult = 1.0` in `backtest_king.py` to match `label_all_features.py`. We also need to implement the calibration from actual Bybit execution logs, likely by adjusting the `FEE` and `SLIPPAGE_VOL_MULT` based on logs. However, the exact log format isn't here, so we will use reasonable calibrated defaults or add a friction calibration function. Wait, the decision was "Calibrate from actual Bybit execution logs immediately". This implies we might need to read a log file or adjust the fixed friction constants. We will set standard Bybit friction: 0.055% taker, 0.02% maker. Let's set `FEE = 0.0006` (approximate mixed).

### 3. `diagnostics/signal_quality_report.py`
This needs to be created from scratch. It must:
- Loop through all 6 symbols and all models.
- Print OOF accuracy, label distribution, confusion matrix, and directional precision.
- Provide a detailed per-model, per-symbol breakdown.

## Validation Architecture
- Check label distribution.
- Ensure the backtester constants exactly match the labeler constants.
- The `signal_quality_report.py` output should clearly show confusion matrices and >52% accuracy for passing models.
