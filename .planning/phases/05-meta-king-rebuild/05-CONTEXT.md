# Phase 5: Meta-King Rebuild - Context

**Goal**: Rebuild the Meta-King ensemble using only validated submodels, stripped of autoregressive leakage, and generate final backtests.

## Implementation Decisions
- We will comment out/remove the section in `train_meta_model.py` generating lag features (`consensus_prob_down_lag1`, `consensus_agreement_4b`, etc) to strictly prevent any temporal leakage.
- We will build a unified script to run the Meta King training and standard backtest pipeline on all symbols to verify end-to-end viability.
- We will generate a `model_registry.csv` capturing the OOF output footprint.

## Canonical Refs
- `Neuronova/models/train_meta_model.py`
- `Neuronova/backtest/backtest_king.py`
