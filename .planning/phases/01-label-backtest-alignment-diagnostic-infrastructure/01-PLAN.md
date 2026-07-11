# Phase 1: Label-Backtest Alignment & Diagnostic Infrastructure - Plan

## Requirements
- SIGNAL-01: Redesign triple-barrier labeling so barriers exactly match backtester.
- BACKTEST-01: Symmetric or TP-favoring R:R.
- BACKTEST-04: Report backtest metrics on label-aligned horizon.
- INFRA-01: Unified diagnostic script for all symbols.

## Wave 1: Label and Backtest Alignment

### 1-01-01: Align label_all_features.py to TP-favoring R:R
- **Description**: Update the labeling parameters to enforce a 2% TP / 1% SL R:R profile.
- **Implementation**: 
  - Edit `Neuronova/labeling/label_all_features.py`.
  - Update constants: `TP_PCT = 0.020` and `SL_PCT = 0.010`.
  - Update default arguments in `process_symbol` and `run_labeling_pipeline`: `tp_mult = 2.0`, `sl_mult = 1.0`.
- **Validation**: `<automated>` `python Neuronova/labeling/label_all_features.py --help`

### 1-01-02: Align backtest_king.py constants to Labeler
- **Description**: Match the backtester constraints with the labeler constraints and adjust friction to reality.
- **Implementation**:
  - Edit `Neuronova/backtest/backtest_king.py`.
  - Update `TAKE_PROFIT = 0.020` and `STOP_LOSS = 0.010`.
  - Update `tp_mult = 2.0`, `sl_mult = 1.0` in the dynamic config defaults.
  - Set `FEE = 0.0006` (blended realistic Bybit fee for maker/taker + spread adjustments).
- **Validation**: `<automated>` `python Neuronova/backtest/backtest_king.py --help`

## Wave 2: Diagnostic Infrastructure

### 1-01-03: Create diagnostics/signal_quality_report.py
- **Description**: Build a unified diagnostic script that loops over all 6 symbols and models to expose signal quality.
- **Implementation**:
  - Create `diagnostics/signal_quality_report.py`.
  - Write logic to iterate over `symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "AVAXUSDT", "BNBUSDT", "DOGEUSDT"]` and models in `MODEL_OOF_FILES` from `backtest_king.py`.
  - For each pair, load the true labels from `labeled.parquet` and soft predictions from `*_oof.parquet`.
  - Align data by `timestamp`.
  - Calculate label distribution (Neutral, Long, Short), directional accuracy (ignoring Neutral), confusion matrix, and precision.
  - Flag any model not reaching >52% directional accuracy.
  - Output results in a formatted table.
- **Validation**: `<automated>` `python diagnostics/signal_quality_report.py --help`
