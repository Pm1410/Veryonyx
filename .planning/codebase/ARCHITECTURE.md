---
last_mapped_commit: "unknown"
---
# Architecture

## System Design
Neuronova is a modular quantitative trading pipeline built around a Meta-Ensemble (Meta-King) model.

## Core Layers
1. **Data Acquisition (`fetch/`):** Pulls market data using ccxt.
2. **Feature Engineering (`features/`, `labeling/`):** Constructs features and applies labeling logic (dual labeling).
3. **Specialist Models (`models/`):** 
   - Generates Out-Of-Fold (OOF) soft predictions.
   - Divided into categories: `classical_ml`, `deep`, `reinforcement_learning`, `predictive_models`.
4. **Meta-Ensemble Orchestrator (`models/meta_ensemble/`):** Aggregates specialist predictions into final trade signals.
5. **Backtesting Engine (`backtest/`):** Simulates real-world market friction (slippage, funding rates, taker fees) against the Meta-King's signals (e.g., `backtest_king.py`).
6. **Execution (`execution/`):** Converts signals to actual orders (`signal_to_order.py`, `execute_trade.py`).

## Data Flow
Market Data (OHLCV) -> Features -> Specialist Models (OOF Predictions as Parquet) -> Meta-King Orchestrator -> Final Trade Signal -> Backtest Engine / Live Execution.
